# A5 调度交接 L2 泳道图

[阅读主报告《A5 动态调度的代价与 PGO 日历的交接下限》](a5-scheduler-handoff-hardware-analysis.zh.md)

| 案例 | 动态 HBG | 动态 Percounter | PGO 日历 |
| --- | --- | --- | --- |
| c1a_reuse | [动态 HBG](swimlanes/c1a_reuse__dynamic_hbg__L2.pftrace) | [动态 Percounter](swimlanes/c1a_reuse__dynamic_percounter__L2.pftrace) | [PGO 日历](swimlanes/c1a_reuse__pgo_calendar__L2.pftrace) |
| 六段 MIX 链 | [动态 HBG](swimlanes/full_wave_mix_chain__dynamic_hbg__L2.pftrace) | [动态 Percounter](swimlanes/full_wave_mix_chain__dynamic_percounter__L2.pftrace) | [PGO 日历](swimlanes/full_wave_mix_chain__pgo_calendar__L2.pftrace) |

六张图均可使用 Perfetto 打开。动态运行库为 `b0ebc8daa`，PGO 日历为 `bec6809ab`。业务 L0 时间见主报告。
