//! Bilingual (EN default + ZH) TUI strings — port of upstream
//! `redrsi_serve/gui.py` `I18N_TUI` (`:21-104`) and `normalize_lang`
//! (`:105-107`).
//!
//! Brand adjustment (repo-wide precedent, M2 tui): upstream's
//! "RedRSI-Serve" title token renders as "rsi-serve" (the binary name);
//! every other string is verbatim. Language selection mirrors upstream:
//! explicit `--lang` argument wins, else the `REDRSI_LANG` env var, else
//! `en`; any value starting with "zh" (case-insensitive) selects Chinese
//! (`normalize_lang` `gui.py:105-107`). The live `[L]` hotkey toggle
//! (`gui.py:345-347`) maps to [`Lang::toggle`].

/// Display language. `Default` is English (upstream default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    /// English (default).
    #[default]
    En,
    /// 中文.
    Zh,
}

impl Lang {
    /// Live-toggle parity (`gui.py:346-347`: `active_lang = "zh" if
    /// active_lang == "en" else "en"`).
    pub fn toggle(self) -> Self {
        match self {
            Self::En => Self::Zh,
            Self::Zh => Self::En,
        }
    }

    /// Short badge shown next to the title (`gui.py:126`).
    pub fn badge(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Zh => "中文",
        }
    }
}

/// `normalize_lang` parity (`gui.py:105-107`): explicit arg wins over the
/// env var, empty/unknown falls back to `en`, anything starting with "zh"
/// (after strip+lower) selects Chinese. Empty strings are falsy in the
/// upstream `or` chain, so `Some("")` falls through to the env var.
pub fn normalize_lang(explicit: Option<&str>, env: Option<&str>) -> Lang {
    let raw = explicit
        .filter(|s| !s.is_empty())
        .or_else(|| env.filter(|s| !s.is_empty()))
        .unwrap_or("");
    let raw = raw.trim().to_lowercase();
    if raw.starts_with("zh") {
        Lang::Zh
    } else {
        Lang::En
    }
}

/// One localized frame string table. Field-for-field mirror of the
/// `I18N_TUI["en"]` / `I18N_TUI["zh"]` dicts (`gui.py:22-61` / `:62-101`);
/// `{n}` / `{s}` placeholders are filled at render time exactly as the
/// upstream `.format()` calls do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strings {
    pub title: &'static str,
    pub status: &'static str,
    pub stop_reason: &'static str,
    pub wall: &'static str,
    pub target: &'static str,
    pub llm_load: &'static str,
    pub throughput: &'static str,
    pub full_batch: &'static str,
    pub fast_probe: &'static str,
    pub roofline: &'static str,
    pub ceiling: &'static str,
    pub stop_at: &'static str,
    pub accel_lock: &'static str,
    pub locked_by: &'static str,
    pub idle_lock: &'static str,
    pub ready_q: &'static str,
    pub eval_occ: &'static str,
    pub dev_samples: &'static str,
    pub idle_frac: &'static str,
    pub sample_age: &'static str,
    pub q_policy: &'static str,
    pub profile: &'static str,
    pub merged: &'static str,
    pub cpu_pre: &'static str,
    pub no_ready: &'static str,
    pub total: &'static str,
    pub wait: &'static str,
    pub est_svc: &'static str,
    pub waterfall: &'static str,
    pub stage_share: &'static str,
    pub decode: &'static str,
    pub last_autoscale: &'static str,
    pub agents_hdr: &'static str,
    pub hotspots_hdr: &'static str,
    pub accepted_hdr: &'static str,
    pub none_accepted: &'static str,
    pub rejected_hdr: &'static str,
    pub footer: &'static str,
}

/// String table for [`Lang`].
pub fn strings(lang: Lang) -> &'static Strings {
    match lang {
        Lang::En => &EN,
        Lang::Zh => &ZH,
    }
}

// Verbatim from `gui.py:22-61` except the title brand token
// ("RedRSI-Serve" → "rsi-serve", repo precedent).
static EN: Strings = Strings {
    title: "rsi-serve · Multi-Agent Serving Optimization Terminal",
    status: "Status",
    stop_reason: "Stop Reason",
    wall: "Elapsed",
    target: "Target",
    llm_load: "Solver LLM",
    throughput: "Throughput",
    full_batch: "Batch E2E",
    fast_probe: "FastProbe",
    roofline: "Roofline SOL",
    ceiling: "Ceiling",
    stop_at: "Stop @",
    accel_lock: "Task Scheduler",
    locked_by: "LOCKED by",
    idle_lock: "IDLE (ready for next hot-swap / cached candidate)",
    ready_q: "ReadyQ",
    eval_occ: "Dev. Busy (Eval Lock)",
    dev_samples: "Device SM/AICore samples: mean",
    idle_frac: "Idle sample fraction",
    sample_age: "Sample age",
    q_policy: "Task Scheduling: time-aware SJF + aging | Pending",
    profile: "Profiler",
    merged: "merged updates",
    cpu_pre: "Async CPU prechecks",
    no_ready: "No-ready bubble",
    total: "total",
    wait: "wait",
    est_svc: "est. eval",
    waterfall: "Waterfall",
    stage_share: "Stage Share: Prefill",
    decode: "Decode",
    last_autoscale: "Last Role Adaptation",
    agents_hdr: "[Adaptive Multi-Agent Workflow Pool ({n} Active) · Profiler->Analyze->Implement->Apply->Measure->Review->Decide]",
    hotspots_hdr: "[Live Hardware Kernel Hotspots]",
    accepted_hdr: "[Accepted Lossless Optimizations (E2E Fidelity Gate Passed): {n}]",
    none_accepted: "(No candidate accepted yet — establishing lossless improvements...)",
    rejected_hdr: "[Zero-Trust Blocked / Auto-Reverted Trials: {n} (No-Gain Streak: {s})]",
    footer: "[L] Switch Language (EN/中文)  |  [Q / Ctrl+C] Detach TUI (daemon keeps running)  |  Stop: ./redrsi-serve stop",
};

// Verbatim from `gui.py:62-101` except the title brand token.
static ZH: Strings = Strings {
    title: "rsi-serve · 多智能体推理服务自进化终端看板",
    status: "状态",
    stop_reason: "停止原因",
    wall: "已运行",
    target: "目标模型",
    llm_load: "驱动大模型",
    throughput: "无损吞吐",
    full_batch: "全量耗时",
    fast_probe: "快筛探针",
    roofline: "Roofline SOL",
    ceiling: "理论上限",
    stop_at: "收敛阈值",
    accel_lock: "验证任务调度",
    locked_by: "独占评测中:",
    idle_lock: "空闲待命 (随时派发下一项热更新/缓存重启候选)",
    ready_q: "就绪队列",
    eval_occ: "设备评测忙占比",
    dev_samples: "硬件算力采样均值",
    idle_frac: "空闲采样占比",
    sample_age: "采样延迟",
    q_policy: "调度策略: 时间感知短评测优先 (SJF) + 老化防饥饿 | 待处理",
    profile: "剖析状态",
    merged: "次合并更新",
    cpu_pre: "异步 CPU 预检/编译",
    no_ready: "队列空等气泡",
    total: "累计",
    wait: "等待",
    est_svc: "预计耗时",
    waterfall: "阶段瀑布流",
    stage_share: "耗时占比: Prefill",
    decode: "Decode",
    last_autoscale: "最近角色自适应",
    agents_hdr: "[自适应多智能体工作流池 ({n} 在役) · Profiler->Analyze->Implement->Apply->Measure->Review->Decide]",
    hotspots_hdr: "[实时硬件算子热点剖析]",
    accepted_hdr: "[已采纳无损优化提交 (端到端数值无损门禁通过): {n}]",
    none_accepted: "(尚无采纳记录 — 正在并发探索第一笔无损突破...)",
    rejected_hdr: "[零信任拦截 / 自动回滚记录: {n} (连续未晋级: {s})]",
    footer: "[L] 切换中英文 (中文/EN)  |  [Q / Ctrl+C] 退出看板 (后台优化继续运行)  |  停止任务: ./redrsi-serve stop",
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_lang_matches_upstream_rules() {
        // gui.py:105-107 — explicit wins, "zh*" => zh, else en.
        assert_eq!(normalize_lang(None, None), Lang::En);
        assert_eq!(normalize_lang(Some("en"), Some("zh")), Lang::En);
        assert_eq!(normalize_lang(Some("zh"), None), Lang::Zh);
        assert_eq!(normalize_lang(None, Some("ZH-cn")), Lang::Zh);
        assert_eq!(normalize_lang(None, Some("  zh  ")), Lang::Zh);
        assert_eq!(normalize_lang(Some(""), Some("zh")), Lang::Zh);
        assert_eq!(normalize_lang(Some("  "), Some("zh")), Lang::En);
        assert_eq!(normalize_lang(None, Some("de")), Lang::En);
    }

    #[test]
    fn toggle_is_an_involution() {
        assert_eq!(Lang::En.toggle(), Lang::Zh);
        assert_eq!(Lang::Zh.toggle(), Lang::En);
        assert_eq!(Lang::En.toggle().toggle(), Lang::En);
    }

    #[test]
    fn badges_match_upstream() {
        assert_eq!(Lang::En.badge(), "EN");
        assert_eq!(Lang::Zh.badge(), "中文");
    }

    #[test]
    fn string_tables_have_identical_key_shape() {
        // Compile-time guarantee via the shared struct; spot-check a few
        // verbatim strings against gui.py:22-61 / :62-101.
        assert!(EN.title.contains("rsi-serve"));
        assert!(ZH.title.contains("多智能体"));
        assert!(EN.footer.contains("./redrsi-serve stop"));
        assert!(ZH.footer.contains("./redrsi-serve stop"));
    }
}
