# Trade RL documentation

このtreeは**現行の技術仕様と研究判断の正本**だけを保持する。実装の真偽はsource・public API・contract testsと照合する。過去の計画・migration・実験経緯はGit history、GitHub Issue/PR、再現可能な研究evidenceで追跡し、current docsへ作業日誌を追記し続けない。

## 基盤・共通研究方法の正本

- [AGENTS.md](AGENTS.md) — Agentの読み順序、更新matrix、検証・保持規則。`tools.agent_docs_context` で必要節を抽出可能
- [architecture/lean-core.md](architecture/lean-core.md) — causal data、strategy/risk、execution、会計、artifact不変条件
- [architecture/package-boundaries.md](architecture/package-boundaries.md) — package責務、public API、依存方向
- [architecture/controlled-experiment-loop.md](architecture/controlled-experiment-loop.md) — Study/Experiment/EvidenceSet、lineage、freeze
- [architecture/final-evaluation-authorization.md](architecture/final-evaluation-authorization.md) — sealed unused-future認可境界
- [architecture/research-assurance.md](architecture/research-assurance.md) — G0–G5、反証条件、研究証拠の妥当性
- [architecture/single-use-stage-claims.md](architecture/single-use-stage-claims.md) — 新規プロトコル向けの単回予約台帳
- [architecture/portfolio-decision-trace.md](architecture/portfolio-decision-trace.md) — opt-in shared-portfolioでの行動・risk承認・約定と口座変化のtrace
- [architecture/ppo-rollout-boundary.md](architecture/ppo-rollout-boundary.md) — 終了済みIssue #810 P3 synthetic PPOのrollout境界診断・固定履歴と研究側参照
- [architecture/synthetic-ridge-outer-refit.md](architecture/synthetic-ridge-outer-refit.md) — 合成データ限定のRidge再学習・モデル切替・口座継続性の契約

## 固定された研究判断・履歴

- [research/current-status.md](research/current-status.md) — 現行の研究判断・証拠リンク・未完了gate
- [research/ppo-rollout-boundary-protocol.md](research/ppo-rollout-boundary-protocol.md) — 固定48/72-step synthetic比較条件と受入基準
- [research/ppo-rollout-boundary-results.md](research/ppo-rollout-boundary-results.md) — synthetic結果・不成立の判定・provenance・限界

## リポジトリ分離・フォルダ整理

- [研究基盤と個別研究の分離計画](plans/repository-split.md) — 2リポジトリの目標責務、時間軸の拡張、研究から基盤へのIssue routing、最適化、配布・研究保証・CI・証拠保全、段階的cutover。別repoの統合Draftでpolicy・比較条件・合成検証の移行を進めている。研究側の移行台帳・現況は [研究リポジトリ](https://github.com/shuntatsu/trade_rl_research) を参照する。旧研究の実行経路は一括退役対象。新しい実行権限は移管せず、固定証拠を保全する。

## 変更目的から選ぶ

- **実装・公開API**：まず [package boundaries](architecture/package-boundaries.md) と [lean core](architecture/lean-core.md)、次に対象source・tests。
- **研究仮説・結果の解釈**：[research assurance](architecture/research-assurance.md) と [current status](research/current-status.md)。研究済みの判定とunused-data境界は結果を見て書き換えない。
- **Study / freeze / final評価**：[controlled experiment](architecture/controlled-experiment-loop.md) と [final authorization](architecture/final-evaluation-authorization.md)。
- **M2公開境界の専用OS主体準備**：[operator-only provisioning](../deploy/m2-publication/README.md)。使い捨て受入環境の準備に限定し、実配備の完全性や研究実行は認可しない。
- **Agent・CI・文書の変更**：[AGENTS.md](AGENTS.md) とroot [AGENTS.md](../AGENTS.md)。Human Guideは [非正本の閲覧・開発入口](../guide/README.md) を参照。

## Markdown整合性

すべての**Git追跡対象** `.md`（この`docs/`だけでなくGuide、root、Agent Skill、PR template、active spec/plan、ライセンス告知を含む）の相対リンクは、読み取り専用の次の検査で確認する。

```bash
python -m tools.markdown_links --check
```

検査は存在するlocal target、Git treeの外への参照、危険なURI scheme、コード例内の誤検知を扱う。inline画像ラベル内の候補は画像として成立した場合だけ除外し、単なる未閉鎖ラベルで後続のリンクを隠さない。検査器はリポジトリの文書向けの限定的な構文scanであり、CommonMark/GFM全構文やHTMLのレンダリング等価性を保証しない。外部URLの到達性、fragment/heading anchorの正しさ、文章・研究内容の正確性は保証しない。Guideのsource fingerprint、研究の承認・実験認可、ライセンス監査も別の検査で扱う。

正本文書とsourceの**意味上の不一致**には、別の検査 `python -m tools.docs_source_consistency --check` をFast Push / Full CIの両方で使用する。退役対象の再導入や、現行の未登録harnessを拒否する。旧AGY/BREADTH等の実行・検証コードは固定Git履歴に保管し、研究側の新規実行認可には用いない。これが証明するのは**登録した部分的な意味契約**だけで、あらゆる文の正しさや収益・独立研究レビューは保証しない。新規の経済規範には専用のas-of・会計反例も追加する。

## Active work（完了までは暫定）

旧研究別の記述は固定履歴への案内であり、現行基盤の実行入口ではない。研究の状態・判定を変更せず、新規実行には研究側で別の承認が必要。

### 親計画・実験管理

- [研究 #19](https://github.com/shuntatsu/trade_rl_research/issues/19) — 非LLM売買研究の親計画。[研究 #20](https://github.com/shuntatsu/trade_rl_research/issues/20) はTier D R3・歴史的回復、[研究 #2](https://github.com/shuntatsu/trade_rl_research/issues/2) は移行・cleanup。旧 [#810](https://github.com/shuntatsu/trade_rl/issues/810) は原設計・研究証拠・sourceが固定するowner認可コメントの参照先として保持する。Issue移管はrunner/consumption authorityのcutoverではなく、現行判断はresearch/current-status.mdを正本とする。

### キャリー・資金調達・クロスセクション

- Prospective carry: [specs/funding-carry-paper.md](specs/funding-carry-paper.md) / [plans/funding-carry-paper.md](plans/funding-carry-paper.md)
- Multi-symbol carry development screen (pre-registered, no data read): [specs/funding-carry-multisymbol.md — historical](plans/repository-split.md#一括退役記録)
- Cross-sectional low-volatility / funding-contrarian perp book on untouched symbols (pre-registered; DEV run, DISJOINT then FORWARD pending): [specs/xs-lowvol-funding.md — historical](plans/repository-split.md#一括退役記録)

### トレンド・売買ルール

- Directional exits: [specs/reduce-only-exits.md](specs/reduce-only-exits.md) / [plans/reduce-only-exits.md](plans/reduce-only-exits.md)
- Trend following with fast stops (closed historical revision 2, NO_WINNER): [research archive and pinned historical specification](https://github.com/shuntatsu/trade_rl_research/blob/main/migration/trend_stop_archive.json)
- Signal diagnosis run SD2 (frozen protocol v4, runner implemented, not run on real data): [specs/signal-diagnosis-run.md — historical](plans/repository-split.md#一括退役記録)
- Daily trend breadth screen (pre-registered, one-shot, class 2 known-used data, not yet run; no economic result): [specs/trend-breadth.md — historical](plans/repository-split.md#一括退役記録)
- Trend-OOS: [v1 historical protocol and consumed BACKCAST — historical](plans/repository-split.md#一括退役記録); [v2 cash-account software-only successor (HOLD) — historical](plans/repository-split.md#一括退役記録). Neither is fresh OOS/profitability authorization.
- Ported agy anchor OOS: [historical v1 with DEV/BACKCAST_2020 receipts (BACKCAST_2020 INVALID); further economic execution HOLD, FORWARD not authorized — historical](plans/repository-split.md#一括退役記録).
- Trend short-exit arms FORWARD (pre-registered, one-shot, no economic run yet; Status: Active, awaiting independent review): [specs/trend-exit-arms-forward.md — historical](plans/repository-split.md#一括退役記録)
- Hierarchical MTF long/short perp system (pre-registered prospective FORWARD from 2026-12-01, not yet run, no data read; software PR, authorizes nothing economic, needs independent review and a per-stage G4 relay): [specs/mtf-combo-forward.md — historical](plans/repository-split.md#一括退役記録)
- BTC vol-targeted trend ensemble (HOLD: BACKCAST consumed with a defective result that decides nothing; Amendment 3 FORWARD-only protocol 2026-12-01 to 2027-11-30 awaits review/G4; FORWARD unauthorized): [specs/btc-trend-ensemble.md — historical](plans/repository-split.md#一括退役記録)
- Forward test of agy's Round 17 `CLEAN_ALL` arm at gross ≤ 1 (pre-registered; INTERIM_A reported as not a decision, FINAL at or after 2027-05-02): [specs/agy-clean-all-forward.md — historical](plans/repository-split.md#一括退役記録)

### RL・モデル比較

- Learning lab method registry (draft, software harness and synthetic tests only): [specs/learning-lab-registry.md — historical](plans/repository-split.md#一括退役記録)
- RL execution overlay for the agy anchor (development study draft, not yet run): [specs/anchor-rl-execution-dev.md — historical](plans/repository-split.md#一括退役記録)
- Core7 MTF Shadow-Anchor PPO (Phase 0 software and synthetic validity only, not yet run on market data): [specs/core7-mtf-shadow-anchor-ppo.md — historical](plans/repository-split.md#一括退役記録)
- Low-turnover strategy family screen (pre-registered, one-shot, exploratory ceiling, not yet run): [specs/lowturn-family-screen.md — historical](plans/repository-split.md#一括退役記録)

## 情報の所有先と更新

`architecture/`は恒久仕様、`research/`は現行判断、`specs/`・`plans/`は独立して必要な`Status: Active`の作業だけ。完了した暫定文書は残存契約を恒久仕様に反映して削除し、`docs/history`・`docs/archive`は作らない。履歴の正本はGit history。

コードの意味が変われば該当architectureとtestsを同一PRで更新する。研究の判定は結果・Dataset消費履歴を再分類せずresearch/current-status.mdを**差分更新**する。進捗履歴やTask/branch管理はGitHub Issue/PRとAgent Coordination Plane v1の責務であり、docsへ全文複製しない。

[Human Guide](../guide/README.md) は非正本の説明UI。内容変更は対象pageとsource fingerprint / code referenceを照合し、必要なtopicだけrefreshする。Pages公開状態は実際のGitHub設定・deploymentで確認する。

`LICENSE`・`LICENSES/`内のライセンス、provenance、third-party noticeおよびimmutable研究artifactは通常のdocs削除対象外。
