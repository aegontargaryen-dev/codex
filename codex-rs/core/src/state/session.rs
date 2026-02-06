//! Session-wide mutable state.

use codex_protocol::models::ResponseItem;
use std::collections::HashMap;
use std::collections::HashSet;

use crate::codex::SessionConfiguration;
use crate::context_manager::ContextManager;
use crate::protocol::RateLimitSnapshot;
use crate::protocol::TokenUsage;
use crate::protocol::TokenUsageInfo;
use crate::truncate::TruncationPolicy;

#[derive(Debug, Clone, Default)]
pub(crate) struct AutoCompactionState {
    pub(crate) turn_index: u64,
    pub(crate) active_turn_id: Option<String>,
    pub(crate) auto_compactions_this_turn: u32,
    pub(crate) last_auto_compact_turn_index: Option<u64>,
    pub(crate) last_pre_tokens: Option<i64>,
    pub(crate) last_post_tokens: Option<i64>,
}

/// Persistent, session-scoped state previously stored directly on `Session`.
pub(crate) struct SessionState {
    pub(crate) session_configuration: SessionConfiguration,
    pub(crate) history: ContextManager,
    pub(crate) latest_rate_limits: Option<RateLimitSnapshot>,
    pub(crate) server_reasoning_included: bool,
    pub(crate) dependency_env: HashMap<String, String>,
    pub(crate) mcp_dependency_prompted: HashSet<String>,
    /// Whether the session's initial context has been seeded into history.
    ///
    /// TODO(owen): This is a temporary solution to avoid updating a thread's updated_at
    /// timestamp when resuming a session. Remove this once SQLite is in place.
    pub(crate) initial_context_seeded: bool,
    /// Previous rollout model for one-shot model-switch handling on first turn after resume.
    pub(crate) pending_resume_previous_model: Option<String>,
    pub(crate) auto_compaction_state: AutoCompactionState,
}

impl SessionState {
    /// Create a new session state mirroring previous `State::default()` semantics.
    pub(crate) fn new(session_configuration: SessionConfiguration) -> Self {
        let history = ContextManager::new();
        Self {
            session_configuration,
            history,
            latest_rate_limits: None,
            server_reasoning_included: false,
            dependency_env: HashMap::new(),
            mcp_dependency_prompted: HashSet::new(),
            initial_context_seeded: false,
            pending_resume_previous_model: None,
            auto_compaction_state: AutoCompactionState::default(),
        }
    }

    // History helpers
    pub(crate) fn record_items<I>(&mut self, items: I, policy: TruncationPolicy)
    where
        I: IntoIterator,
        I::Item: std::ops::Deref<Target = ResponseItem>,
    {
        self.history.record_items(items, policy);
    }

    pub(crate) fn clone_history(&self) -> ContextManager {
        self.history.clone()
    }

    pub(crate) fn replace_history(&mut self, items: Vec<ResponseItem>) {
        self.history.replace(items);
    }

    pub(crate) fn set_token_info(&mut self, info: Option<TokenUsageInfo>) {
        self.history.set_token_info(info);
    }

    // Token/rate limit helpers
    pub(crate) fn update_token_info_from_usage(
        &mut self,
        usage: &TokenUsage,
        model_context_window: Option<i64>,
    ) {
        self.history.update_token_info(usage, model_context_window);
    }

    pub(crate) fn token_info(&self) -> Option<TokenUsageInfo> {
        self.history.token_info()
    }

    pub(crate) fn set_rate_limits(&mut self, snapshot: RateLimitSnapshot) {
        self.latest_rate_limits = Some(merge_rate_limit_fields(
            self.latest_rate_limits.as_ref(),
            snapshot,
        ));
    }

    pub(crate) fn token_info_and_rate_limits(
        &self,
    ) -> (Option<TokenUsageInfo>, Option<RateLimitSnapshot>) {
        (self.token_info(), self.latest_rate_limits.clone())
    }

    pub(crate) fn set_token_usage_full(&mut self, context_window: i64) {
        self.history.set_token_usage_full(context_window);
    }

    pub(crate) fn get_total_token_usage(&self, server_reasoning_included: bool) -> i64 {
        self.history
            .get_total_token_usage(server_reasoning_included)
    }

    pub(crate) fn set_server_reasoning_included(&mut self, included: bool) {
        self.server_reasoning_included = included;
    }

    pub(crate) fn server_reasoning_included(&self) -> bool {
        self.server_reasoning_included
    }

    pub(crate) fn record_mcp_dependency_prompted<I>(&mut self, names: I)
    where
        I: IntoIterator<Item = String>,
    {
        self.mcp_dependency_prompted.extend(names);
    }

    pub(crate) fn mcp_dependency_prompted(&self) -> HashSet<String> {
        self.mcp_dependency_prompted.clone()
    }

    pub(crate) fn set_dependency_env(&mut self, values: HashMap<String, String>) {
        for (key, value) in values {
            self.dependency_env.insert(key, value);
        }
    }

    pub(crate) fn dependency_env(&self) -> HashMap<String, String> {
        self.dependency_env.clone()
    }

    pub(crate) fn begin_turn_for_compaction(&mut self, turn_id: &str) {
        self.auto_compaction_state.turn_index =
            self.auto_compaction_state.turn_index.saturating_add(1);
        if self.auto_compaction_state.active_turn_id.as_deref() != Some(turn_id) {
            self.auto_compaction_state.active_turn_id = Some(turn_id.to_string());
            self.auto_compaction_state.auto_compactions_this_turn = 0;
        }
    }

    pub(crate) fn note_auto_compaction_attempt(&mut self, pre_tokens: i64) {
        self.auto_compaction_state.auto_compactions_this_turn = self
            .auto_compaction_state
            .auto_compactions_this_turn
            .saturating_add(1);
        self.auto_compaction_state.last_auto_compact_turn_index =
            Some(self.auto_compaction_state.turn_index);
        self.auto_compaction_state.last_pre_tokens = Some(pre_tokens);
    }

    pub(crate) fn note_auto_compaction_result(&mut self, post_tokens: i64) {
        self.auto_compaction_state.last_post_tokens = Some(post_tokens);
    }

    pub(crate) fn can_auto_compact_now(
        &self,
        turn_id: &str,
        total_tokens: i64,
        auto_compact_limit: i64,
        low_watermark_ratio: f32,
        cooldown_turns: u32,
        max_compactions_per_turn: u32,
        min_gain_tokens: i64,
    ) -> bool {
        if total_tokens < auto_compact_limit {
            return false;
        }

        if self.auto_compaction_state.auto_compactions_this_turn >= max_compactions_per_turn {
            return false;
        }

        if let Some(last_turn) = self.auto_compaction_state.last_auto_compact_turn_index {
            let since_last = self
                .auto_compaction_state
                .turn_index
                .saturating_sub(last_turn);
            let same_turn = self.auto_compaction_state.active_turn_id.as_deref() == Some(turn_id);
            if !same_turn && since_last < u64::from(cooldown_turns) {
                return false;
            }
        }

        if let (Some(pre), Some(post)) = (
            self.auto_compaction_state.last_pre_tokens,
            self.auto_compaction_state.last_post_tokens,
        ) && self.auto_compaction_state.active_turn_id.as_deref() == Some(turn_id)
        {
            let gain = pre.saturating_sub(post);
            if gain < min_gain_tokens {
                return false;
            }
        }

        if let Some(last_post) = self.auto_compaction_state.last_post_tokens {
            let low_watermark = ((auto_compact_limit as f32) * low_watermark_ratio) as i64;
            if last_post < low_watermark {
                return false;
            }
        }

        true
    }
}

// Sometimes new snapshots don't include credits or plan information.
fn merge_rate_limit_fields(
    previous: Option<&RateLimitSnapshot>,
    mut snapshot: RateLimitSnapshot,
) -> RateLimitSnapshot {
    if snapshot.credits.is_none() {
        snapshot.credits = previous.and_then(|prior| prior.credits.clone());
    }
    if snapshot.plan_type.is_none() {
        snapshot.plan_type = previous.and_then(|prior| prior.plan_type);
    }
    snapshot
}
