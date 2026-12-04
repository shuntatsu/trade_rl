## このページの役割

ここは初見向けの学習順ではなく、概念を理解した後に**どのpackage / class / functionが何を所有するかを引く参照ページ**です。

## Ownership

| 領域 | 所有する責務 | 所有しないもの |
| --- | --- | --- |
| integrations | provider固有レスポンスを内部source evidenceへ変換。Binance source close-timeの新規検証は明示的な `strict_source_close_v2` のみを対象とし、元のミリ秒／マイクロ秒単位の終了時刻を切り捨てずに検査します。データソースと集計側のポリシーはキャッシュ利用中に切り替えず、1時間足以外の足を要求するときには未検証ラッパーを拒否し、Datasetの基準足が4時間でも集計済みデータを無条件には信用しません。従来の `reconstructed_v1` と公開済みDataset IDは変更せず、外部アダプタが元の足を改変していないことやデータ公開時刻まで証明するものではありません | 売買判断 |
| data | causalな`MarketDataset`、availability、staleness、dataset identity、検証済みartifactのidentity/data読込 | strategy固有の意思決定 |
| strategies | 共通観測から論理的な売買意図を返す。forecast familyは`supervised.py`でcausal training rowsと、正の元unit multiplierを使う正確な整数ns validationを共有し、保有経過時間とminimum-hold制約も実約定数量を基準に共有する。cost-aware forecastはReplayのbudget・actual weight・filled sideを使って離散targetを選び、AdaptiveはReplay由来のgross returnと実約定quantityでprotective exitを判断する | fill、fee、accounting |
| risk | turnover、exposure、drawdown等のhard limitを適用。optionalなportfolio risk modelは流動性capの非有限・消失・極小領域での過大な上方丸めを拒否し、極小領域で検出された投影underflowは厳密値との不一致を拒否し、最終weightの診断値を返す。無効な制約のための中間投影は行わない | entry/exitの経済判断 |
| simulation | fill、cost、funding、borrow、margin、`BookState`、新Study用の純粋なfinancial objective/clock宣言。明示的なstrict cross証拠金の数値契約は`simulation/margin.py`が所有し、注文受付と実約定前の会計検査で共有します | winner判断、Study実行 |
| evaluation | Dataset / Strategy / Risk / Executionを共通評価経路へ結ぶ。研究protocolごとの適格性・勝者選択を明示する | Dataset構築、strategy runtime |
| artifacts / research evidence | runや研究判断を再現可能な証拠として固定。共通のstrict JSON decoderを使う読込では、重複キー、非有限数、UTF-8に変換できない単独サロゲートを拒否し、正常なUnicode文字とcanonical bytesを保持する。schema・digestの検証は各readerの責務。Candidateの凍結済みmetadataでは、通常の文字列・数値へ変換すると型偽装が見えなくなる入力を先に拒否する。scalar subclassの状態を保持してcoverageを変えられる形にもせず、正当なJSONのidentityは維持する。directory artifactはOS側の置換禁止付きatomic renameで公開し、同時に作られた空の保存先も上書きしない。対応しない環境では公開を拒否する | strategy runtime |

## Dependency direction

```text
integrations
    ↓
data
    ↓
strategies
    ↓
risk
    ↓
simulation
    ↓
evaluation
    ↓
artifacts / evidence
```

この矢印は説明上の責務・データの方向です。見た目の近さや配列順から存在しない依存を追加しません。

## 主要な実装入口

| 日本語での役割 | 実identifier |
| --- | --- |
| 市場データの共通契約 | `trade_rl.data.market.MarketDataset` |
| 検証済みDataset identityとデータの同時読み込み | `trade_rl.data.load_published_market_dataset_artifact` |
| 単銘柄戦略の共通interface | `trade_rl.strategies.interface.SingleSymbolStrategy` |
| hard riskの所有者 | `trade_rl.risk.pretrade.PreTradeRisk`（turnoverと緊急マスクの型も検査） |
| 新しいStudyのfinancial objective / capital / clock contract | `trade_rl.simulation.objectives.ObjectiveContract` / `CapitalContract` / `BoundObjectiveClock` |
| 約定・会計の所有者 | `trade_rl.simulation.execution.MarketExecutor` |
| 数値portfolio状態を一native barずつ継続する所有者 | `trade_rl.simulation.stateful.portfolio_session.SharedPortfolioSession` |
| 単銘柄の共通評価リプレイ | `trade_rl.evaluation.replay.run_single_symbol_replay` |
| 共通資金の複数銘柄リプレイ | `trade_rl.evaluation.replay.run_shared_cash_replay` |
| 固定action sequenceによる共通資金replay | `trade_rl.evaluation.replay.run_scripted_shared_cash_replay` |
| 全銘柄portfolio policyのnumeric共通replay | `trade_rl.evaluation.replay.run_shared_portfolio_replay` |
| cash / fixed rule / Ridge / joint PPOのin-memory native比較 | `trade_rl.evaluation.runs.portfolio_family_comparison.run_four_family_shared_portfolio_replay` |
| declared runtime scenarioで4方式を同じnative coreへ接続 | `trade_rl.evaluation.runs.portfolio_family_scenario_replay_v2.run_four_family_shared_portfolio_scenario_replay_v2` |
| scenario v2のfour-family attemptとstrict result reload | `trade_rl.evaluation.runs.portfolio_family_scenario_attempt_v2.run_four_family_portfolio_scenario_attempt_v2` / `load_four_family_portfolio_scenario_attempt_v2` |
| 固定4方式attemptの予約・逐次journal・strict completion | `trade_rl.evaluation.runs.portfolio_family_attempt.run_four_family_portfolio_attempt` / `load_four_family_portfolio_attempt` |
| fixed four-family resultのstrict artifact reload | `trade_rl.evaluation.runs.portfolio_family_result_artifact.load_four_family_portfolio_result_artifact` |
| opt-in joint portfolio Gym adapter | `trade_rl.strategies.rl.portfolio_env.SharedPortfolioGymEnv` |
| joint Gym observationのfit-scope-bound変換 | `trade_rl.strategies.rl.portfolio_transform.PortfolioObservationTransform` / `PortfolioGymObservationWrapper` |
| declared runtime scenarioのstrict bundle loaderとobservation wrapper | `trade_rl.strategies.rl.portfolio_scenario_inference.load_portfolio_scenario_inference_bundle` / `trade_rl.strategies.rl.portfolio_scenario_runtime.PortfolioScenarioGymObservationWrapperV2` |
| scenario-bound runtimeのPPO decision adapter | `trade_rl.strategies.rl.portfolio_scenario_inference.PortfolioScenarioInferencePolicy` |
| two-attempt post-freeze input metadata roster | `trade_rl.evaluation.experiments.four_family_input_manifest.FourFamilyPostFreezeInputManifest` |
| runtime execution scenarioの純粋なversioned declaration | `trade_rl.strategies.rl.portfolio_runtime_scenario.PortfolioRuntimeExecutionScenarioV2` |
| opt-in Gym episode event journal | `trade_rl.strategies.rl.portfolio_episode_journal.PortfolioEpisodeJournalWrapper` |
| opt-in SB3 policy forward sample journal | `trade_rl.strategies.rl.portfolio_policy_sample_journal.PortfolioPolicySampleJournal` |
| opt-in joint PPO inference bundle publisher / strict loader | `trade_rl.strategies.rl.portfolio_inference_bundle.publish_portfolio_inference_bundle` / `load_portfolio_inference_bundle` |
| portfolio policyへ渡すcurrent snapshotの組み立て | `trade_rl.strategies.portfolio_observation.build_portfolio_decision_snapshot` |
| immutable全銘柄snapshotとtarget proposal | `trade_rl.strategies.portfolio.PortfolioDecisionSnapshot` / `PortfolioTargetProposal` |
| built-in単銘柄戦略をnumeric portfolio policyへ接続 | `trade_rl.strategies.portfolio_adapter.SingleSymbolPortfolioPolicyAdapter` |
| 明示的なcash zero-target policy | `trade_rl.strategies.portfolio_adapter.CashPortfolioPolicy` |
| 費用控除後の多銘柄allocator | `trade_rl.strategies.allocation.cost_aware.CostAwareAllocationPolicy` |
| 等weight buy-and-hold対照 | `trade_rl.strategies.allocation.buy_and_hold.BuyAndHoldPortfolioPolicy` |
| 共通資金でのstrategy factory比較 | `trade_rl.evaluation.comparison.strategies.compare_shared_cash_strategy_factories` |
| 約定数量から保有期間を進める共通規則 | `trade_rl.strategies.position_duration.next_position_age_bars` |
| filled exposureを使うforecast intent utility | `trade_rl.strategies.forecasts.controller.CostAwareForecastIntentController.decide_for_position` |
| Ridge forecast modelのimmutable artifact | `trade_rl.strategies.forecasts.ridge_artifact.publish_ridge_forecast_artifact` |
| frozen Ridgeを使う4-arm shared-cash比較 | `trade_rl.evaluation.runs.compare_ridge_artifact_shared_cash` |
| 4-arm比較結果のwrite-once保存とstrict reload | `trade_rl.evaluation.runs.publish_ridge_comparison_artifact` / `load_ridge_comparison_artifact` |
| 4-arm比較を予約・provenance採取・失敗保持する | `trade_rl.evaluation.runs.run_ridge_comparison_attempt` |
| 保有期間Studyの固定protocol・risk条件 | `trade_rl.evaluation.experiments.contracts.study.StudyPlan` |
| 独立口座v1の適格性・選択 | `trade_rl.evaluation.experiments.protocols.ppo_holding_metrics` |
| 共通資金v2の適格性・選択 | `trade_rl.evaluation.experiments.protocols.ppo_shared_cash_holding_metrics` |

`simulation.objectives`はafter-cost ledgerから渡されたequity値を固定初期資本で
正規化するpure declaration ownerです。`BoundObjectiveClock`はUTC evaluation windowと
finite economic horizonの秒数一致を検証します。opt-inの`SharedPortfolioGymEnv`と
`fit_shared_portfolio_ppo`はこのboundとgamma-one equity-delta rewardを使用しますが、
legacy単銘柄PPOのreward・gamma・terminal既定は変えません。宣言や接続だけで
台帳検算、Study認可、winner selection、収益性の証拠は成立しません。

`PortfolioRuntimeExecutionScenarioV2`はplan/training/transform/checkpointのdigestと、完全な
base/runtime `ExecutionCostConfig`、canonical digest、10個のcost/latency allowlist差分を記録する
pure declarationです。`portfolio_scenario_inference`は別のopt-in v2 loaderを提供し、external
scenario/source/bundle pinsと実際のforward contextをcheckpoint deserialization前に検証します。
既存v1 matchingは緩めず、fit統計も再利用します。別の明示的なv2 evaluation entryは、
このverified checkpointをcash・Trend・Ridge・joint PPOの
4つのnative armへ渡し、scenarioのruntime costを全armへ適用したin-memory comparisonを返します。
strict v1入口とTier-2 facadeは変わりません。inference loaderとscenario replay自体はin-memoryですが、別の
`run_four_family_portfolio_scenario_attempt_v2`がnative arm rowとprovenanceを保存し、strict result reload後にcompletionを記録します。
`publish_four_family_portfolio_scenario_result_artifact_v2` / `load_four_family_portfolio_scenario_result_artifact_v2`も明示的なv2 result APIです。
この保存機能はscenarioやnumeric stress recipeを選ばず、gate・経済結果の証拠も作りません。

約定コストは、実際にfillした非ゼロ費用を浮動小数点のunderflowで0に潰して無償約定と扱わないよう、BookStateへ反映する前に検査します。zero fillや真のゼロ費用は認めます。詳細は「約定コストと会計」を参照してください。

約定の標準破産評価は口座価値をゼロで下限処理します。人工研究で明示的に
`MarketExecutor(insolvency_valuation="retain_debt")` を選んだ場合だけ、
負債を持つraw `BookState` を維持し、破産後の注文・追加barを停止します。
この設定はexecution policyの別identityです。旧`interval_net_return` と
`interval_log_return`は有限な診断値に丸めるため、負債損失や継続的な
収益性の正本ではありません。原R3のsource/市場会計の検証を代替しません。

詳細なpath、line、signature、関連testは、このページ末尾の**実装を確認する**から開けます。

共通資金の比較はstrategy armごとに全symbolを一つのaccountでreplayします。armとsymbolごとにfresh strategy adapterを使い、既存replayのcost・funding・borrow・turnover diagnosticsからmetricsを作ります。これはmodel fittingやwinner selectionを行うAPIではありません。

固定action sequence用のopt-in replayでは、`None`がactorの新しい判断なしを表し、既存targetとpending orderを進めます。`HOLD_QUANTITY`は実bookのsigned quantityを保ち、未約定remainderをcancelします。hard riskは引き続き縮小・flattenでき、既存`SingleSymbolStrategy` interfaceは変わりません。

別のopt-in `run_shared_portfolio_replay`は既定で各eligible native barで全symbolを一度に観測し、numeric target vectorをsimulation-owned sessionから既存のshared risk・execution・accounting loopへ渡します。sessionは同じBookState・MarketExecutor・native indexを次のbarへ引き継ぎ、public book viewはcloneを返します。inputはcurrent-row featuresとdetached account/order/risk factsだけをtuple/scalarで保持し、free/reserved cashやopaque order identityを追加しません。exact quantity HOLDはrisk projectionがweightを変えない場合だけ残り、latency-aware actor boundary後のterminal settlementはsession内のrisk-owned pathで進みます。legacy intent resultとledger schemaはそのままです。

明示的に判断するfine barを指定すると、それ以外の区間は新しいactor判断なしで進みます。決定論的な非レバレッジの成行注文に限り、現在の保有・残注文の全約定後・銘柄ごとの部分約定による最大露出をリスク検査します。許容される残注文は元のID・数量・約定可能時刻を維持し、許容されなければ通常のHOLD取消・リスク縮小を行います。新しいv3台帳で予定・実際のactor indexと判断のない区間を区別し、既定のv1/v2台帳はデータクラスのフィールド構成も含めて維持します。現在markによる検査は将来の約定価格でのリスクを保証せず、終端決済の残高検査も必要です。

`SingleSymbolPortfolioPolicyAdapter`は、このnumeric seam向けにexact built-in constant、trend、Ridge strategyだけを固定symbol rosterと明示budgetで束ねます。現在のfilled sideはsnapshotのexact quantityから求め、Ridge cost proxyを含む既存strategy callbackへactual weight/quantityとbudgetを渡します。同一roster内のstrategy instance再利用を拒否し、比較orchestratorはarmごとにfresh instanceを構築します。legacy cached target/minimum-hold、pending-aware action、exact-quantity HOLDや任意strategy parityは提供せず、より豊かなaction semanticsはdirect `PortfolioPolicy`で表します。callback/output失敗後のadapterはpoisonされ、後続proposalを返しません。

`decide_for_position` はStrategy packageのutilityで、直接呼び出しに加えて、cost-aware設定かつbudget付きobservationを受け取るRidge / LightGBM adapterから使われます。filled quantity/weight、forecast、同じlogical intentのoptionalなcached targetから`PositionIntent`を返します。simple switch-cost proxyは帳簿feeではなく、canonical replayはその後に既存のhold制約、risk、execution、会計を適用します。

Ridge artifactは既存のfrozen model parametersと宣言されたfit contextを一つのcanonical JSONへ保存します。load時にはartifact digestと呼出し元が期待するbindingを検証します。これはfitの独立証明や評価結果ではなく、既存の`RidgeForecastStrategy`へ渡せるmodelを安全に保存・復元する契約です。

`compare_ridge_artifact_shared_cash` はpaired loaderが一回の検証で返すpublished Datasetとcaller-bound Ridge artifactを使い、cash・legacy hysteresis・position-aware zero-cost・position-aware costの4 armを同じexplicit replay条件で実行します。各armは独立したshared-cash bookを持ち、terminal settlementとledger evidenceは既存replayが担当します。返り値は使用した正確なconfigを保持します。opt-inでは、同じfrozen modelの予測とzero forecastを、同一の成熟済みlog-return pairで比較するdiagnosticsも返します。このAPIはfitやwinner選択を行わず、宣言されたbindingを過去のfit手順の独立証明として扱いません。

`publish_ridge_comparison_artifact` はその完全な4-arm返り値を一つのcanonical JSONへwrite-once保存します。必須の外部digestを使うloaderは、full ledger、returns、metrics、config、ordered symbol、Dataset/model境界、caller-supplied provenanceを検証してdeep read-only payloadを返します。returnsは`BASE_BAR`・elapsed-years未指定・共通annualizationに固定し、flat no-order cash/equity flowと利用可能なfunding event合計を照合します。cash armはtrade/rebalance、closed/open-position、realized net/gross trading P&Lがゼロで、FLATのまま正負のcash interestを保持できます。returnから再計算したinterval-end drawdownとledger intrainterval maximum drawdownは別々に扱い、前者が後者以下であることだけを検証します。ledger v2が独立fieldを持たないdelisting/split settlement proceedsを含む全fill-to-cash再構築は主張しません。保存profileは宣言データのままで、replay前後のsource/runtime採取やfit証明を追加しません。opt-in diagnosticsはartifact v2へ保存し、default v1 artifactの読込互換を保ちます。hourly horizon labelsは重なるためpair countは独立sample数ではなく、metricはprequential predictionやP&Lを示しません。このstorage capabilityだけではStudy protocol、winner選択、研究結果、profitabilityを示しません。

`run_ridge_comparison_attempt` は新しいattempt rootを入力読込前に予約し、exact config/binding/pathとcaller context digestを記録します。比較を一度実行し、その前後に既存provenance ownerを呼びます。変化がなければ結果をpublish・strict reloadし、最後にcompletionを記録します。失敗も記録し、比較が返した後なら各armのledger mappingをpartial evidenceとして残します。これはlocal software attempt boundaryであり、global retry budget、approval、fit、研究結果を追加しません。

`run_four_family_portfolio_attempt` はfixed cash / Trend / Ridge / joint-PPO comparator専用の別attempt wrapperです。one-shot local rootを確保し、比較の完了observerから受け取った各family rowを次arm開始前に保存します。全4rowのcanonical resultとprovenanceをstrict reloadしてからcompletionを記録し、failure journalが書ける場合はphaseと前段のrowを残します。journal write自体が失敗した場合は元例外を維持します。native ledgerを保存するだけで再計算せず、このwrapperからfit・winner選択・研究結果は生まれません。

決済専用注文の識別・受付は注文モデルと受付処理が担当します。流動性の配分処理は実際の約定順で残高を制限し、口座への約定反映と注文残量の失効はstateful実行処理が担当します。取引所固有の最小発注額の例外は、この能力とは別に検証する必要があります。

PPO環境と各replayは、分割後の数量単位に希望数量を換算します。目標を注文数量へ変換するsimulationの処理はBookStateのマーク価格を使い、注文の参照価格・limit・stopは取引価格を使います。評価と注文の価格基準を分けても、約定・会計の所有者は共通のMarketExecutorです。

保有数量がまだない口座は、同じsimulationの処理が現在の市場マーク価格を解決してからエントリー数量を求めます。初期価格を省略したBookStateも、この経路で処理できます。

`position_duration` は学習とreplayで共通の保有age規則を定義し、`contracts.study` は結果前にprotocolとriskを固定します。v1 selectorは独立口座、v2は`run_shared_cash_replay`のportfolio-level return/DD/excess/terminal stateから適格性を再計算します。bootstrapはDatasetとStudyPlanのみを準備します。

Task18のnumeric replayも同じsessionを使います。明示的な終端予約、risk後の重み一致HOLD、債務保持はopt-inで、既定経路は従来どおりです。人工専用の凍結入力、保存済み完了armの読取り専用検証、外部pin付き祖先handoffの再確認と累積pendingの後継runへのdispatchはtools側の責務であり、人工全行列の検証driverはtests側で固定fixtureと証拠を扱い、strategyやsimulationが別ledgerを作るものではありません。

共通replayの任意native advance observerは実行の観測事実のみを返し、人工Task18の進捗保存・checkpoint間隔・失敗receiptへの反映はtools側で所有します。

## 境界を見るときのチェック

- data層へstrategy判断を入れていないか。
- strategy層へfee/accountingを重複実装していないか。
- risk層が経済的なentry/exit判断まで所有していないか。
- evaluationが別のP&L authorityを作っていないか。
- artifactがsource/runtime provenanceから切り離されていないか。

責務が二重化すると、同じ候補でも経路によって結果が変わり、比較可能性が失われます。

固定秒数の `FinancialClockContract` に加え、UTC暦月Spotの共有口座学習には `CalendarMonthFinancialClockContract` を明示します。月数・実経過秒・UTC境界を別schemaでbindし、観測変換とforward bindingでも固定秒へ近似しません。固定scenario-v2は対象外です。
