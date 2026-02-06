use std::sync::Arc;

use crate::Prompt;
use crate::codex::Session;
use crate::codex::TurnContext;
use crate::context_manager::ContextManager;
use crate::context_manager::is_codex_generated_item;
use crate::error::Result as CodexResult;
use crate::protocol::CompactedItem;
use crate::protocol::CompactionMetadata;
use crate::protocol::CompactionSource;
use crate::protocol::EventMsg;
use crate::protocol::RolloutItem;
use crate::protocol::TurnStartedEvent;
use codex_protocol::items::ContextCompactionItem;
use codex_protocol::items::TurnItem;
use codex_protocol::models::BaseInstructions;
use codex_protocol::models::ResponseItem;
use tracing::info;

pub(crate) async fn run_inline_remote_auto_compact_task(
    sess: Arc<Session>,
    turn_context: Arc<TurnContext>,
) {
    run_remote_compact_task_inner(&sess, &turn_context).await;
}

pub(crate) async fn run_remote_compact_task(sess: Arc<Session>, turn_context: Arc<TurnContext>) {
    let start_event = EventMsg::TurnStarted(TurnStartedEvent {
        model_context_window: turn_context.model_context_window(),
        collaboration_mode_kind: turn_context.collaboration_mode.mode,
    });
    sess.send_event(&turn_context, start_event).await;

    run_remote_compact_task_inner(&sess, &turn_context).await;
}

async fn run_remote_compact_task_inner(sess: &Arc<Session>, turn_context: &Arc<TurnContext>) {
    if let Err(err) = run_remote_compact_task_inner_impl(sess, turn_context).await {
        let event = EventMsg::Error(
            err.to_error_event(Some("Error running remote compact task".to_string())),
        );
        sess.send_event(turn_context, event).await;
    }
}

async fn run_remote_compact_task_inner_impl(
    sess: &Arc<Session>,
    turn_context: &Arc<TurnContext>,
) -> CodexResult<()> {
    let compaction_item = TurnItem::ContextCompaction(ContextCompactionItem::new());
    sess.emit_turn_item_started(turn_context, &compaction_item)
        .await;
    let mut history = sess.clone_history().await;
    let base_instructions = sess.get_base_instructions().await;
    let deleted_items =
        trim_remote_input_with_preflight(&mut history, turn_context.as_ref(), &base_instructions);
    if deleted_items > 0 {
        info!(
            turn_id = %turn_context.sub_id,
            deleted_items,
            "trimmed history items before remote compaction"
        );
    }

    // Required to keep `/undo` available after compaction
    let ghost_snapshots: Vec<ResponseItem> = history
        .raw_items()
        .iter()
        .filter(|item| matches!(item, ResponseItem::GhostSnapshot { .. }))
        .cloned()
        .collect();

    let pre_tokens = history
        .estimate_token_count_with_base_instructions(&base_instructions)
        .unwrap_or(0);
    let prompt_input = history.for_prompt();
    let prompt = Prompt {
        input: prompt_input.clone(),
        tools: vec![],
        parallel_tool_calls: false,
        base_instructions: base_instructions.clone(),
        personality: turn_context.personality,
        output_schema: None,
    };

    let mut new_history = sess
        .services
        .model_client
        .compact_conversation_history(
            &prompt,
            &turn_context.model_info,
            &turn_context.otel_manager,
        )
        .await?;
    if turn_context.compaction_config.enabled_v2 && !validate_remote_compacted_history(&new_history)
    {
        if turn_context.compaction_config.remote_fallback_to_local {
            let fallback_history = fallback_local_compacted_history(
                sess,
                turn_context,
                &prompt_input,
                &base_instructions,
            )
            .await;
            return persist_compaction_result(
                sess,
                turn_context,
                compaction_item,
                fallback_history,
                pre_tokens,
                deleted_items,
                0,
                CompactionSource::RemoteFallbackLocal,
                false,
            )
            .await;
        }
        // keep behavior deterministic; if fallback disabled then leave response untouched
    }

    if !ghost_snapshots.is_empty() {
        new_history.extend(ghost_snapshots);
    }
    persist_compaction_result(
        sess,
        turn_context,
        compaction_item,
        new_history,
        pre_tokens,
        deleted_items,
        0,
        CompactionSource::Remote,
        true,
    )
    .await
}

pub(crate) fn trim_remote_input_with_preflight(
    history: &mut ContextManager,
    turn_context: &TurnContext,
    base_instructions: &BaseInstructions,
) -> usize {
    let mut deleted_items = 0usize;
    let Some(context_window) = turn_context.model_context_window() else {
        return deleted_items;
    };

    while history
        .estimate_token_count_with_base_instructions(base_instructions)
        .is_some_and(|estimated_tokens| estimated_tokens > context_window)
    {
        let Some(last_item) = history.raw_items().last() else {
            break;
        };
        if !is_codex_generated_item(last_item) {
            break;
        }
        if !history.remove_last_item() {
            break;
        }
        deleted_items += 1;
    }

    deleted_items
}

pub(crate) fn validate_remote_compacted_history(items: &[ResponseItem]) -> bool {
    if items.is_empty() {
        return false;
    }
    let mut history = ContextManager::new();
    history.replace(items.to_vec());
    let normalized = history.for_prompt();
    if normalized.is_empty() {
        return false;
    }
    normalized.iter().any(|item| {
        matches!(
            item,
            ResponseItem::Message { role, .. } if role == "user" || role == "assistant"
        )
    })
}

fn fallback_summary_text(input: &[ResponseItem]) -> String {
    let assistant = input.iter().rev().find_map(|item| match item {
        ResponseItem::Message { role, content, .. } if role == "assistant" => {
            content.iter().rev().find_map(|entry| match entry {
                codex_protocol::models::ContentItem::OutputText { text } => Some(text.clone()),
                _ => None,
            })
        }
        _ => None,
    });
    let suffix = assistant.unwrap_or_else(|| "(no summary available)".to_string());
    format!("{}\n{}", crate::compact::SUMMARY_PREFIX, suffix)
}

async fn fallback_local_compacted_history(
    sess: &Arc<Session>,
    turn_context: &Arc<TurnContext>,
    input: &[ResponseItem],
    _base_instructions: &BaseInstructions,
) -> Vec<ResponseItem> {
    let initial_context = sess.build_initial_context(turn_context.as_ref()).await;
    let user_messages = crate::compact::collect_user_messages(input);
    let summary = fallback_summary_text(input);
    let mut rebuilt =
        crate::compact::build_compacted_history(initial_context, &user_messages, &summary);
    let ghost_snapshots: Vec<ResponseItem> = input
        .iter()
        .filter(|item| matches!(item, ResponseItem::GhostSnapshot { .. }))
        .cloned()
        .collect();
    rebuilt.extend(ghost_snapshots);
    rebuilt
}

async fn persist_compaction_result(
    sess: &Arc<Session>,
    turn_context: &Arc<TurnContext>,
    compaction_item: TurnItem,
    new_history: Vec<ResponseItem>,
    pre_tokens: i64,
    preflight_trimmed_items: usize,
    assistant_signal_items: u32,
    source: CompactionSource,
    validation_passed: bool,
) -> CodexResult<()> {
    sess.replace_history(new_history.clone()).await;
    sess.recompute_token_usage(turn_context).await;
    let post_tokens = sess.get_total_token_usage().await;
    let (gain_tokens, compression_ratio) =
        crate::compact::summarize_compaction_metrics(pre_tokens, post_tokens);
    let strategy = match turn_context.compaction_config.strategy {
        crate::config::CompactionStrategy::QualityFirst => "quality_first",
        crate::config::CompactionStrategy::LatencyFirst => "latency_first",
        crate::config::CompactionStrategy::CostFirst => "cost_first",
    };

    let compacted_item = CompactedItem {
        message: String::new(),
        replacement_history: Some(new_history),
        metadata: Some(CompactionMetadata {
            version: 2,
            source,
            strategy: strategy.to_string(),
            pre_tokens,
            post_tokens,
            gain_tokens,
            compression_ratio,
            preflight_trimmed_items: u32::try_from(preflight_trimmed_items).unwrap_or(u32::MAX),
            assistant_signal_items,
            validation_passed,
        }),
    };
    sess.persist_rollout_items(&[RolloutItem::Compacted(compacted_item)])
        .await;
    sess.emit_turn_item_completed(turn_context, compaction_item)
        .await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_remote_compacted_history;
    use codex_protocol::models::ContentItem;
    use codex_protocol::models::ResponseItem;
    use pretty_assertions::assert_eq;

    #[test]
    fn validate_remote_compacted_history_rejects_empty() {
        assert_eq!(validate_remote_compacted_history(&[]), false);
    }

    #[test]
    fn validate_remote_compacted_history_accepts_minimal_message_history() {
        let items = vec![ResponseItem::Message {
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "summary".to_string(),
            }],
            end_turn: None,
            phase: None,
        }];
        assert_eq!(validate_remote_compacted_history(&items), true);
    }
}
