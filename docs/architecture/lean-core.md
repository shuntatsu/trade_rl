# Lean core architecture

## 結論

Trade RLの現行coreは、**causalなmarket data、1つのexecution/accounting ledger、hard risk、small strategy interface、銘柄ごとの独立評価**に絞る。

旧U-series、旧Causal Alpha世代、mandatoryな `teacher -> admission -> BC -> RL`、研究DB、UI、世代別runnerは現行研究経路の必須条件ではない。Git historyに残る旧architectureをcurrent treeへ戻さない。

現在の研究目的は、**実運用では一度に1銘柄を独立accountとして売買する**一方、銘柄IDに依存しない共通strategy/model/policyを複数銘柄の学習・検証へ適用し、未知・未使用の銘柄や期間でも転用可能な汎用性を検証することである。複数銘柄のtraining dataを使うことは、複数銘柄を同時保有するshared-cash portfolioを意味しない。各銘柄への適用ではpoint-in-time情報と同一の約定・会計条件を使い、コスト控除後の結果がunused dataでも維持されるかを確認する。

## Core flow

```text
causal raw / venue evidence
        ↓
MarketDataset + immutable dataset artifact
        ↓
strategy logical intent (SHORT / FLAT / LONG)
        ↓
hard risk / feasibility
        ↓
MarketExecutor + BookState
        ↓
independent per-symbol replay
        ↓
metrics / comparison / robustness / immutable run artifact
```

## Financial objective declarations

`trade_rl.simulation.objectives` は、新しいfinite-horizon Study用のpure contractを
宣言する。`CapitalContract` は銘柄別の独立accountなら各bookの初期equityを、shared
portfolioなら一つのbookの初期equityを保持し、分母を初期capitalの合計へ固定する。
`ObjectiveContract` の `net_profit_objective_v1` は、callerが渡すterminal after-cost
equityとnet external cash flowから、一回のrealized endpointを
`(Σ terminal equity − Σ initial equity − Σ net external flow) / Σ initial equity`
として表す。depositは正、withdrawalは負で、external flowはprofitに数えない。
`net_equity_increment` は同じfixed capitalを使うinterval incrementであり、ledgerの
equityやcostを再計算しない。従って、after-cost valuesの供給元と端末処理は既存の
accounting/replay ownerに残る。canonical ID `expected_terminal_net_profit_v1` は
objective identityであり、この宣言が期待値を推定したり利益を保証したりはしない。

`ObjectiveContract` はaware UTCへ正規化した `[evaluation_start,
evaluation_stop_exclusive)`、`settled` / `marked_continuation` endpoint、economics・risk・
deployment recipe digests、最大drawdownの宣言をidentityへ含める。`FinancialClockContract`
は正のinteger秒単位のdecision/execution/reward intervalとfinite horizon、gamma、
GAE lambda、reward schemaを検証し、discountを経過時間から計算する。
`BoundObjectiveClock` は評価期間のelapsed secondsが宣言horizonと完全一致する場合だけ
両contractを結ぶ。`terminal_profit_aligned` は `equity_delta_v1` と `gamma == 1.0`
の代数的条件だけを示し、実環境でのreward parityを証明しない。

明示 `CalendarMonthFinancialClockContract` は別の `calendar_month_financial_clock_v1`
として、UTC暦月のdecision/execution/reward各1本、実際の月数とelapsed seconds、
gamma=1のequity delta、native step単位のrolloutとGAE lambdaを宣言する。固定の秒数は
持たない（interval_secondsはNone）。`BoundObjectiveClock` はfirst-day UTC midnightから
正確な月数を進めた境界と実経過秒の両方を照合し、別schemaでbindする。従来の
`financial_clock_v1` と `bound_objective_clock_v1` のpayload/digestは変更しない。

明示 `SessionFinancialClockContract` は別の `session_financial_clock_v1` として、
呼出元が独立に確定した初期markと全処理closeの整数UTC ns列、nominal processing barの秒数、
実経過horizon、gamma=1のequity delta、decision step単位のrolloutとGAE lambdaを束縛する。
各境界は秒単位で、期間内の実際の間隔はnominal秒以上でなければならない。固定間隔はNone。
`BoundObjectiveClock` は実際の開始・終了時刻とhorizonを別schemaで照合する。
時刻列の宣言はvenue calendarの取得・完全性証明ではない。

これらはopt-in declarationsであり、宣言そのものは台帳検算・Study認可・profitabilityを
証明しない。現行のopt-in `SharedPortfolioGymEnv` は `BoundObjectiveClock` を要求し、
`fit_shared_portfolio_ppo` は金融clockとgamma-one equity-delta rewardを接続する。
ただしlegacy単銘柄PPOの従来reward `log1p(interval_net_return)`、`gamma=0.99`、
`settle_terminal_position=False` の既定は変わらない。これらの接続も新しいfinancial
ledger、winner rule、実市場学習・収益性の証拠を成立させない。

## Data contract

`MarketDataset` はpoint-in-timeで観測可能な情報だけをdecisionへ渡す。

必須条件:

- `feature_available_time <= decision_time` を満たす。featureのinformation/availability timeはdecision timeを越えない。
- `MarketDataset.periods_per_year` はannualization clockを表すpositive integerであり、booleanやfractional/non-finite frequencyは拒否する。 CONTINUOUSのregular cadenceはACT/365Fの1年（365日）のnanosecond数をbar durationで整数除算し、余りがある場合は拒否する。浮動小数点の許容誤差による近似frequencyや3d/1wの丸めは認めない。既存の正当なinteger clockとidentityは維持し、native calendar feature/annualizationをlegacy Dataset replayの対応と混同しない。明示native v8/v9および可変session v10は別のopt-in有理数frequency契約である。
- `trade_rl.data._timestamps` はtyped `datetime64` 値をsigned nanosecond clockへ正確に正規化するinternal helperを一つだけ所有する。raw tickとunit multiplierを整数演算し、範囲とsub-nanosecond precisionをcast前に検証する。public data facadeへはexportしない。
- `timestamps` と明示された `available_at` は、計算に使う `datetime64[ns]` へlosslessに変換できる値だけを受け入れる。nanosecond範囲外へのunit変換によるwrapと、sub-nanosecond精度の切り捨ては拒否する。NaTも拒否し、有効なcoarser-unit timestampの表現は維持する。 銘柄の `listed_at` / `delisted_at` と動的execution ruleの `effective_at` は構築時および利用時に既存 `utc_timestamp_ns` で正確なUTC nsへ変換する。範囲外または非native datetimeの暗黙coercionを拒否し、未来の銘柄・ルールが過去へwrapされないようにする。economic clock/availabilityとrule観測clockのtyped datetime64はcast前にlossless検証する。 銘柄の有効期間と動的ruleの順序・重複はUTC instantで比較する。新規構築時はruleを発効UTC ns順に正規化し、同一instantの重複を拒否する（DST foldで同じ現地時刻の別instantは区別する）。利用時にも発効UTC nsの厳密増加を再検証する。legacy native seriesはRawMarketSeriesの正規native-endian datetime64[ns]・非空・有限・厳密増加・定間隔という格納時刻の不変条件を再castせず検証する。直接呼び出すlegacy native feature alignmentもordered decision clockとboolean activity maskを検証し、上場前・廃止時刻以降のdecision rowを無効にする。元の時刻文字列表現・保存schema・従来から正しくUTC順だったidentityは維持し、過去の誤ったwall-time順のartifactを新identityに書き換えない。既にwrapされたns値の元時刻は復元できない。
- `CsvMarketDataSource` はISO日時本体のfractionをnanosecondまで整数で保持し、integer epochは従来どおり `abs(value) >= 10^12` をmillisecond、それ未満をsecondとして正確に変換する。日時本体のnanosecond範囲外とnon-zero sub-nanosecond fractionは拒否する。小数秒を含むtimezone offsetはmicrosecond精度で反映し、6桁より細かい桁にnon-zero digitがあるoffsetは拒否する（余分な桁がすべてzeroなら値は失われない）。`RawMarketSeries` のtyped datetime配列もshared helperの整数演算でnsへ正確に変換し、1ns遅れた `available_at` を同時刻へ丸めず後段へ渡す。 `RawMarketSeries` は時刻・公開時刻・OHLCV・funding・tradable等の入力について、NumPy masked array、maskを保持するbuffer/view、opaque owner、ndarray subclassを正規化前に拒否する。通常のndarray/memoryview所有元を、所有配列またはexact bytes/bytearrayまで属性実行なしに辿る。native calendar入力も同じ所有元検査を使う。直接構築する `MarketDataset` でも、optionalのavailability・feature metadata・execution economicsおよびactive aliasを含むすべてのconstructor配列に、変換・alias比較より前に同じ検査を適用する。明示的なavailability maskの通常配列は従来どおり使い、既存の正当な配列の値・identity・保存schemaは変更しない。既存の非配列入力のcoercionはこの所有元検査の対象外。欠損を隠れた値から補完せず、既存の明示的なavailability/tradable契約を使う。呼出元が既にmaskの由来を失った通常配列から欠損を復元するものではない。時系列順序は隣接値を直接比較し、Datasetのperiod deltaが正のint64 nanosecondsへ収まらない入力は拒否する。
- `CandidateRunConfig` の `fit_cutoff`、`evaluation_start`、`evaluation_stop_exclusive` もresolve前に元のISO calendar/range/precisionを検証してからnsへ正規化する。timezone offsetのUTC等価化を維持し、nanosecond範囲外の元時刻とnon-zero sub-nanosecond桁は拒否する。typed `datetime64` はshared data helperのexact integer arithmeticで検証するが、呼出し前に既にwrapされた `datetime64[ns]` から元時刻を復元することはできない。
- supervised labelは `label_end_time < fit_cutoff` で完結し、start/end両端の行がDatasetの `information_available=True`（`row_present`・active・`available_at <= timestamp` の定時公開を含む）であり、かつ両端の `available_at < fit_cutoff` を満たす。欠損barは直前closeを繰り越した値なので、labelの始点にも終点にも使わない。cutoffはevent時刻と公開時刻の両方で半開区間とし、`label_end_time < fit_cutoff` と同じ `<` を使う（`information_available` が `available_at <= timestamp < fit_cutoff` を既に含むため、この比較は防御的な重複検査である）。遅れて公開された行は、cutoff前に到着していても学習labelに採用しない。log-return（`build_causal_forecast_training_set`）とsimple-return（`fit_simple_return_ridge`）は同じ行選択を共有し、以前のlog-return既定経路の「`available_at <= fit_cutoff` のみ」の判定は互換modeなしで置換した（2026-11-28、研究reset）。`ridge_artifact_comparison` のforecast診断targetと `signal_measurement.forward_log_returns`（必須の `information_available` mask）も同じく欠損・遅着行のcloseを始点/終点にしない。
- Task18向けの明示的な単純リターン学習は `trade_rl.strategies.forecasts.simple_return.fit_simple_return_ridge` が所有する。既存の対数リターン学習と同じ行選択（両端点の `information_available=True` および `available_at < fit_cutoff`）・重み付きRidge数値計算を共有し、同一closeの生価格から `end_close / start_close - 1` を直接学習する。対数予測の `expm1` 変換ではない。専用 `SimpleReturnRidgeModel` は通常のlog-return strategy/artifactと交換不可で、`predict_simple_return` は宣言cutoff、feature名順序、availability、有限の実数を検証し、-1未満の予測を拒否する。fit-prefix digestは採用行の銘柄・時刻・公開時刻・価格・特徴量・ラベル・重みを固定し、fit後のsuffixは含めない。marginal varianceは未較正の正則化用proxyであり、conditional risk・口座wealth・実運用可能時刻・producer真正性・収益性を証明しない。既存log-return APIの公開時刻と保存形式は不変。旧Task18の実データplan/streamの復元・実行認可は別の境界。
- Task18の適応版凍結入力は `tools.tier_d_nonrl.task18_frozen_inputs`（`task18_adapted_frozen_inputs_v1`）が所有する。固定clock/rosterのidentity-verified in-memory Datasetから4設定×3 vintageの12モデル、4設定×2銘柄×6,527判断の52,216予測値、24/72h×BASEL0/COST2L0×2銘柄×6,527判断の52,216費用行、同時点の特徴/close/source clockを一度だけ準備する。`task18_costs` は固定fee/full-spread/sqrt-impactの対称reference-notional費用と直近24hのcounted funding proxyを計算し、v7 funding_price_rateがrate×bar-close markと完全一致すること、count/gap/age/availability/quote-notional容量を要求する。COST2L0は実行費用2倍、carry不変、BASEL2はBASEL0費用表を参照する。公開は新規directoryへのno-replace atomic rename、`frozen-plan.bin` は外部SHA-256/byte countを検証してから128 KiB以下のcanonical JSON headerと固定shapeのlittle-endian配列を復元する。復元・厳密時刻のNONRL lookupは再fit/再費用推定/再予測を行わず、CASH・終端区間・stale lookupを拒否する。旧schemaの変換やproducer認証ではなく、元Dataset manifest/arrays/source/runtimeの外部pinを信頼済みownerが別途検証し、native runnerが実snapshotとの一致と実行認可を確認する必要がある。人工v7での証拠はソフトウェア検証だけで、旧実データ成果やTier Dの認可を変更しない。
- Task18のsynthetic-only native接続は `tools.tier_d_nonrl.task18_native` が所有する。外部pinで開いた凍結入力とidentity-verified Datasetを照合し、recipe順の指定arm subsetを1 armずつfresh book・risk・policyで `run_shared_portfolio_replay` に渡す。旧risk-neutral scalar objective（対称な取引・出口費用、Funding、[-1,1]）をexact Fractionの傾き閾値（signalと±2×片道費用）で解き、旧endpoint比較の同値時HOLD・最小turnover・最小絶対値・signed weightを保存する。独立oracleは別のendpoint utility比較を維持する。CASHはflatのまま、他銘柄に注文・保有を作らない。native risk適用後の全重み一致で数量HOLDを選ぶopt-in `hold_unchanged_risk_target` と `insolvency_valuation="retain_debt"` は既定off/floor_zeroであり、既存replay契約を変えない。共有sessionは債務を保持した終了状態を返すが、completed-only replayのReturnSeries範囲外の損失は成功結果に丸めない。72予約区間は既存settlement経路を使用し、微小でもexact残高・pendingがあれば完了を拒否する。`task18_native_oracle` は既存source-ledger検査に加え、実fillのfee/spread/impact、prior-bar quote capacity、注文のsubmit/latency/terminal、post-fill funding、凍結予測に対するscalar proposalとrisk後target/HOLDを照合する。intrabar drawdown全経路、外部producer真正性、実市場での全48 arm実測完了は別の未検証境界。人工入力scopeはcaller宣言であり経済実験認可ではない。
- Task18の人工native完了armを永続化する `task18_native_artifact` は、凍結planとsource bindingから歴史的recipeとは異なる人工receipt recipeを導出し、既にRUNNINGと宣言されたslotの実native observationをsource oracleで再検証する。固定の4ファイル（native-ledger.json、result.json、verification.json、receipt.json）を新規arm directoryへno-replace atomic renameで公開する。復元は全外部SHA-256/size（ledger最大64 MiB、他各4 MiB）を先に検証し、既存ledger schemaの型・固定行数・canonical bytesを再構成する。別BookStateを作らず、読み取り専用の終端factsをcomparison targetとして同一oracleで照合し、元receipt・verifier claimをbyte単位で再構成する。再fit、再費用推定、再予測、native replayを行わない。既存完成receiptを変更できない。人工source reportは供給された宣言で真正性・独立reviewを証明しない。人工専用の `task18_native_recovery` は、このreceipt recipeから停止handoffを検証し、保持済み全armを同じsource oracleで再確認してから、別runへrecipe順の明示pending subsetのみをdispatchする。後継runは先行handoff digestに束縛したrun ID・別lineage.jsonと、新規attempt directoryに元plan/source bytesを保持し、RUNNINGを実行前に保存、完成artifactの再読込後のみCOMPLETEDへ遷移する。opt-inの共通replay `on_native_advance` は実native advanceが戻り、execution observerのindexが一致した直後、失敗し得る診断処理やReturnSeries生成の前にimmutableな区間数/index/equity/drawdownを通知する。人工後継runは各通知を連続性とdrawdown非減少で検査し、初回・64区間ごと・最終・非正のequity時にRUNNINGのprogressをatomic保存する。実行例外時には最新の実観測をFAILEDへ保存し、初回観測前だけnullとする。強制停止は最後に保存されたcheckpointしか証明しない。途中観測があるarmのlate completionは、そのindexのledgerのequity/drawdownが一致しなければ拒否する。負の資産額・100%超のdrawdownも丸めず保持する。公開途中の破損/staging残りは厳格なrosterで拒否する。多段階回復は外部pin付きの全祖先handoff・lineageを順に検証（最大64世代）し、各世代のreceiptを元run IDのまま照合する。lineage v2は祖先digest列・累積保持arm・選択pending subsetを束縛し、祖先欠落・重複・順序違反・選択外のactivity・再完了を拒否する。人工inspect/stage/openの返すfrontierは全系譜の累積完成armと残りpendingを区別し、局所handoffのpendingをdispatchに使わない。同一非分岐系譜の全48-arm識別子を重複なく集約できるが、実市場での全48-arm実行・分岐間のexactly-onceやwriter認可、未観測の内部遷移や強制停止瞬間の完全なfrontier、producer認証、電源断耐久、実市場接続は未確立。 全48-armの人工conformance専用entrypoint `python -m tests.tools.tier_d_nonrl.task18_matrix_witness`（prepare/batch/finalize）は、固定fixtureだけを使い、clean Git HEAD・外部plan/context/run/batch pinを照合する。排他的な単一親が最大12-armのbatchをRUNNINGへ保存し、最大4つの独立子workerが互いに異なるarm directoryへ実native ledger/result/verification/receiptを公開・再検証する。親は全workerの実completionからのみstatusを昇格し、完了宣言と全48-armの192ファイルSHA/size・batch digest chainを読み戻してwitnessを確定する。既存arm再利用・暗黙retry・分散lease・歴史的市場実行は行わない。
- forecast training builderへ渡す`fit_cutoff`と、`CausalForecastTrainingSet`へ直接渡す`label_end_times`は、`data._timestamps`のshared helperを通し、元のdatetime64 unitと正のmultiplier metadataから正確な整数演算でns値を求めてからsigned-nanosecond範囲を確認する。multiplierが0以下のmetadata、`NaT`、範囲外へのwrap、nanosecond未満の端数はscopeやmaturity比較より前に拒否し、正確に表現できるfixed-duration unitとcalendar `Y` / `M` unitを受け入れる。cast後の逆変換一致だけをoverflow判定には使わない。
- Ridge / LightGBM model constructorも同じlossless cutoff normalizerを使う。両strategy adapterは、保存済みobservation timestampが`NaT`の場合と`fit_cutoff > observation.timestamp`の場合に、feature fallbackやpredictionより前に拒否し、同時刻は許す。これはmodelの宣言fit cutoffに対するas-of floorであり、modelの生成・配布時刻、vintage、decision時点での実運用可能性を証明しない。`StrategyObservation`構築前のtimestamp変換で既にwrapされた入力時刻も復元できない。
- `LeanCandidateConfig`と`CandidateRunConfig`のtyped `datetime64` 値も同じshared helperで正確に正規化する。`NaT`、signed-nanosecond範囲外へのwrap、nanosecond未満の端数は拒否し、losslessなcoarser / multiplier / fine unitは受け入れる。ISO文字列のparse semanticsは変えない。入力前に既にwrapされた`datetime64[ns]`から元時刻は復元できない。
- `MarketDatasetBuilder`のglobal集計（one-bar returnのmean/std）はその行でcausally availableなreturnだけを計算し、過去のglobal aggregateをcarryしない。利用可能なrowの`global_feature_staleness_hours`は当該barで生成したため0時間。return sampleが0件のrowは`global_feature_available=False`、`global_feature_missing_reason=1`とし、経過時間が定義できない`global_feature_staleness_hours`には数値配列用の0.0 placeholderを置く。**欠損rowの0.0を「0時間前の予測値が存在する」と解釈してはならず、availability / missing-reasonを必ず参照する。**以前の欠損時の`1.0`はmissing indicatorをhoursとして符号化していた誤りであり、古いDataset artifactは元のbytes/identityのままstrict readerで読み込み、暗黙修正しない。新buildでは配列内容が変わるためDataset identityも変わり得るが、旧artifactを同一Datasetとして再ラベルしない。
- Opt-in `NativeBarClock` / `validate_native_kline_times` / `resample_complete_native_bars` は、明示された UTC elapsed/week/month grid と requested range を検証し、source close 以降・as-of 以下の publication および完全な source member だけを受け入れる。時刻・OHLCV の配列は NumPy ndarray とし、直接の masked array と native ndarray/memoryview owner chain に残る masked origin を変換前に拒否する。呼出し前に既に消失した mask provenance は復元できない。aggregate availability は member publication の最大値、OHLCV は完全な区間から導出する。この検査自体は provider の真正性・finality を証明しない。
- Opt-in `resample_captured_spot_klines` は既に収集済みの Binance Spot UTC combined kline JSON bytes について stream/symbol/interval、明示 boolean finality `x=true`、native inclusive close、event/receipt 順序、完全な requested grid を照合し、trusted caller が供給する受信時刻を availability として同一 resampler へ渡す。3d の位相・ms/us は呼出し側が明示し、1w/1M は専用 calendar clock を必須とする。UTC-offset stream、REST/Vision、未確定・欠落・重複 message を代用しない。ネットワーク収集、Spot 接続の真正性、receipt clock、原本保存や funding/execution の証明ではない。両 API とも legacy Dataset の新 timeframe admission、細粒度の約定経路や経済実行の許可を証明しない。
- Opt-in `trade_rl.data.features.multitimeframe.align_clocked_native_feature` は完全な明示 `NativeBarClock` の close grid から単一銘柄の価格・出来高特徴量を既存の因果的 event/publication および as-of alignment へ渡す。window はnative bar数、staleness は経過時間、上場を跨ぐbarと上場廃止時点以降の決定を拒否する。funding・cross-asset・旧 `FeatureSpec.timeframe` の併用を拒否する。caller が source identity・clock・publication evidence を固定する責任は残る。旧Dataset/timeframe/保存契約の拡張や取引・学習の認可ではない。
- base/nativeで共通の依存窓publication計算は、最後の有効eventまでのnative signed-ns時刻が非減少順なら各有効event自身の公開時刻を窓の厳密な最大値として使う。8192行ずつ隣接順序（chunk境界も含む）と有効なsource start範囲を検証し、順序が逆転する場合は従来のdequeによる厳密な範囲最大値を使う。有効eventがなければNaTの出力だけを返し、未使用の末尾は検査しない。遅延公開・欠損・逆行するsource start・同時公開の時点判定を変えない。旧native/明示clockで共通のas-of alignmentは、有効eventをpublication時刻順に整列し、そのprefixで最大のclose indexを選ぶ。base行は8192行ずつ処理し、各行のpublication cutoff・active mask・stalenessを保持する。epochを跨ぐ経過nsは整数の絶対差を先に計算してからhoursへ変換する。出力配列とnative event roster以外のbase行作業配列を固定chunkに限定し、年単位の履歴でも時点判定・FeatureSpec・Dataset identityを変更しない。全プロセスのRSS/CPU上限ではない。
- 旧native clock（`FeatureSpec.timeframe`）の`RawMarketSeries`にはpresence列がないため、`tradable=False`のnative行を欠損barとして扱う。全FeatureSpecで`row_present=raw.tradable`とし、base clockの欠損行と同様にfeature windowはその行を跨がず、warm-upは次のpresent barから再開する。Binance `NON_TRADABLE_ROWS`の上位足placeholder（価格carry・出来高0）は`tradable=False`かつ`available_at=NEVER_PUBLISHED_AT`（最大の`datetime64[ns]`）であり、要求range終端など呼出し条件に依存する時刻で公開しない。欠損行はeventの公開時刻（依存範囲の最大）に寄与せず（窓内の実在行だけを標本とする出来高z-scoreも、実在行の公開時刻だけで決まる）、`tradable=True`なのにsentinelを持つ行はwarm-up中でも計算前にfail-closedで拒否し、その行に依存するeventの公開も防ぐ。以前はplaceholderを`tradable=True`・`available_at=`要求range終端とし、通常specでは窓に含めていたため、最終base行で捏造価格を含む再帰特徴量（EMA・RSI・MACD・ATR等）が公開され、値と可用性が要求range終端に依存し、1本の欠損後は残り期間で再帰特徴量が回復しなかった。修正後のbuildではgapを含む上位足・sub-base native特徴量（cross-asset用private one-bar returnを含む）の値・可用性とDataset identityが変わり得る。owner判断の研究resetにより旧identityの互換modeは設けない。STRICT、欠損のない範囲、base clockの挙動は変わらない。保存済みの旧artifactは元のbytes/identityのまま扱い、新buildと同一Datasetとして再ラベルしない。ADXのwarm-up長はこの変更の対象外で、main既存の修正（連続区間の2p−1本目から有効）を前提とする。
- 明示 `FeatureSpec.ichimoku_periods=IchimokuPeriods(...)` はversioned `ichimoku_periods_v1` payloadで転換線・基準線・先行span Bのnative bar数と変位をfeature identityへ束縛する。変位0はunshifted、正の変位はcloud系（position/thickness/edge distance/twist）とchikou distanceに限り `alignment=visible_displaced_cloud` を要求し、cloud系は可視行tでt−displacementのspanとtのcloseを使う。最長の使用窓からtまで全行がpresent/active/tradableであることを要求するため、欠損後のwarm-upは再開する。イベントのpublicationは同じ依存範囲の最大値であり、既存as-of/staleness/normalization契約を通す（欠損後も期限内の過去イベントのcarryは既存どおり）。tenkan/kijun distanceは対応する1期間を使い、cloudは3期間全部を使う。cloud edge distance（上抜けは(c−top)/c、下抜けは(c−bottom)/c、雲内は端を含め厳密に0.0）とtwist（(spanA−spanB)/c、符号が雲の色）はcloud系、chikou distanceは因果的な遅行スパン比較(c[t]−c[t−lag])/cで、明示profileではlag=displacement(>0、`visible_displaced_cloud`必須)、暗黙形式は固定lag 26で`lookback=26`を要求し（暗黙のedge distance/twistは固定9/26/52で`lookback=52`を要求し、他のlookbackは無視せず拒否）、依存窓[t−lag,t]全行が使用可能で欠損を橋渡しせず、publicationもその全窓に束縛する。非正・非有限のcloseやspanは拒否し、NaN closeを雲内の0として公開しない。可視行tはt−displacementのspanを使い（MT4型の全変位）、TradingView相当は`displacement=25`（オフセットdisplacement−1、遅行lag 25）で、既定値は変えない。旧lookbackとの混在は拒否する。窓ごとのmonotonic extremaを再利用し、明示profileなしの従来数値・canonical payload・Dataset identityは変更しない。 暗黙の転換線・基準線・cloud系6種類でも、標準FeatureSpecと通常native float64のhigh/low/close配列（呼出し中は外部変更なし）でhigh/lowが全て有限正値の場合に限り、9/26/52の必要な窓ごとに遅延monotonic extrema iteratorを使用する。各iteratorは最初の有効eventの依存窓から始め、現在の有効rowまでだけ読み、欠損後の非連続eventで再初期化する。窓ごとの状態は1回の呼出し内に限定する。全配列の適格性検査は経路選択だけに使い、値・依存窓・公開時刻を変えない。特殊dtype/subclass・非正値・非有限high/low等は従来の窓reduceを維持する。暗黙形式の中値は従来のsum-before-halfであり、明示profileのoverflow-safe中値に変更しない。月足特徴量の対応を月足執行・学習の対応と混同しない。
- 明示 `FeatureSpec.macd_periods=MACDPeriods(fast_period=12, slow_period=26, signal_period=9)` は `macd_periods_v1` としてnative bar単位の3期間をfeature identityに束縛する。正のnative整数とfast < slowを要求し、明示profileではlookback=1とする。MACD lineはslow本目、signal/histogramはslow+signal−1本目から有効となり、最初の連続usable rowをEMAのseed、最初の有効lineをsignalのseedとする。line自体はsignal期間に依存しない。全値を当該closeで割る従来定義を保持する。ストキャスティクス%Dは既存lookbackを%K期間とし、明示 `stochastic_smoothing_period`（正のnative整数）で%Kの単純平均本数を指定できる。初回有効はlookback+smoothing−1本目、依存範囲はその全窓。明示設定ではpresent/active/tradableの欠損でwarm-upを再開し、native eventのpublicationは依存rowの最大時刻を使う。既存のas-of carry/staleness/normalizationに従う。旧設定ではMACD 12/26/9と%Dの3本平滑化、旧lookback解釈、canonical payload、数値とDataset identityを維持する。MACD・ATR・ADX・方向性指標・EMAのscratchは連続区間内に限定し、欠損で分断された履歴でも全履歴サイズの作業配列を区間ごとに確保しない。既存のWilder/EMA seed・更新順序・source startを維持する。 方向性指標(+DI/−DI/DI spread)の出力は、正のnative int period、同形1次元native float64価格とnative bool maskの連続usable区間で、seed以降の候補が8行以上かつ区間長65,536行以下の場合に限り、安全範囲のWilder平均からベクトル除算・clipする。ATRの候補は有限かつ1e100以下、+DM/−DM平均は有限で0または[1e-100, 1e100]とし、従来のATR>1e-12行だけを計算する。範囲外・特殊入力・短区間・上限超過は従来のscalar順序で計算し、非有限値の例外・警告順序を保持する。Wilder再帰・seed・warm-up・欠損reset・公開時刻・identityは不変、この出力最適化はADX/ATRの出力経路を対象としない。 ATR/ADX/方向性指標に共通のTR計算、およびADX/方向性指標のDM入力計算は、8〜65,536行の対象区間と同形1次元native float64価格に限定し、TRは区間内のhigh/low/close、DMはhigh/lowが全て有限かつ[1e-100, 1e100]内の場合だけベクトル差分・比較を使う。TRの初行は従来のhigh−low、後続行は従来の3候補を厳密な>比較で順に選び、同値時は先の候補を保持する。DMの先頭0とup/downの厳密比較・同値時0を維持する。特殊入力・範囲外・短長区間は元のscalar経路を使用し、TR→DM→Wilder平均の順序、例外・警告、再帰seed・更新、source_start・publication・identityを維持する。 Wilder平均は従来のportable_mean seedと逐次乗算→加算→除算のbinary64丸め順序を保ち、native int start/stop/period、正のperiod≤65,536、同形の1次元native float64入力と有効範囲、seed後8〜65,536回の更新を満たす場合に限り、最大256行ずつ処理する。各blockの直前平均と入力全値が0または有限[1e-100, 1e100]なら同一順序のPython float演算を使う。非負入力、period上限とblock長により非zeroの中間値はnormal binary64の安全範囲内に収まる。範囲外block・特殊入力・短長区間は元のNumPy scalar経路と例外・警告を維持し、各blockで再評価する。再帰を結合・近似・並列化せず、seed・warm-up・欠損reset・source_start・publication・Dataset identityは不変。旧ADXのvalid maskだけは因果性の欠陥（#1567のcausality fuzzでstrict xfail）を修正した：連続usable区間の先頭をsとし、TR・+DM・−DMのWilder平均はs+L−1（L本）で始まり、+DI・−DI・DI spreadもs+L−1から有効、DXも同じ位置から、ADXの初期値はDXのoffset L−1..2L−2の平均なので初回ADXはs+2L−2で、ちょうど2L−1本で足りる。従来は2L本未満の区間全体を捨てていたため、ちょうど2L−1本の区間の最終行の可否が後続行の有無に依存していた（全系列ではavailable、そこで切ったprefixではunavailable、値は同一）。修正後は各行の可否がt以前の行だけで決まり、既に有効だった行の値・source start・available_atは不変で、ちょうど2L−1本の区間の最終行が新たに有効になるだけである。DI系とATRは既に正しいwarm-upで変更しない。FeatureSpecのcanonical payloadにfeature計算versionは無く、旧maskを再現するlegacy modeも置かない（2026-11-28 owner判断：研究は全てリセット）。そのためADXを含む新buildでは、ちょうど2L−1本の連続区間を含む場合に限りfeature_availableとDataset IDが変わり得る。保存済みartifactは保存配列でidentityを検証し特徴量を再計算しないため、元のbytes/identityのまま読み込める。旧artifactを新buildと同一Datasetとして再ラベルしない。%Dは各%Kを一度計算して同じportable meanを利用する。明示%D profileの通常の有限正値float32/float64価格配列ではIchimokuと共有するmonotonic extremaを用い、連続区間の%K価格窓を償却線形時間で走査する。暗黙profileと対象外の配列には従来のreduceを維持する。%KとWilliams %Rの独立featureは、標準FeatureSpec/native int lookback、通常native float64のhigh/low/close配列（呼出し中は外部変更なし）、有限正値high/lowの場合に限り、暗黙Ichimokuと共有する遅延monotonic extrema iteratorで連続usable窓の高値・安値を再利用する。非連続eventで再初期化し、他の入力は従来の窓reduceを維持する。spread閾値・比率・%K/%Rの値変換・依存範囲・identityを変えず、%D経路は変更しない。%Dの平滑化は従来どおり窓ごとの固定順序math.fsumであり、長い平滑化窓の計算量はこの改善の対象外。任意期間の演算量や全プロセスRSSの固定上限、月足RL・取引認可を保証しない。
- 明示 `FeatureKind.ADX_CAUSAL`（保存kind `adx_causal_v1`、#1570）は旧 `adx` と同じWilder ADX算式・portable平均・正規化・as-of stalenessを使い、seedを最初の `2 * lookback - 1` 本の連続usable native barで確定する。整数lookbackは正のnative整数。旧 `adx` との違いは、present・activeに加えtradableの欠損でも再warm-upすること（`requires_complete_native_rows`）と別のfeature identityであること。Wilder再帰が依存する連続区間の開始行から当該行までの最大publicationを使う契約は両kindに共通する。#1570は旧 `adx` に追加1本を要求するsegment admissionを歴史的identityのため残したが、2026-11-28 owner判断（研究は全てリセット、legacy互換modeは不要）により旧 `adx` も同じ因果的seedへ修正した（上記）。両kindを同一identityとは扱わない。
- `OBV_SLOPE`・`OBV_CHANGE`・`OBV_ACCELERATION` は、各行の符号付きflow（直前closeとの差の符号×当該volume）を宣言窓 `[source_start, t]` 内でだけ固定順序 `math.fsum`（`portable_sum`）で合計し、同窓のvolume合計で割る。OBV_ACCELERATIONの分子 recent − previous は両半窓の符号付きflowを一つの和として計算し、半窓ごとの丸めによる差の消失を防ぐ。従来の連続区間先頭からの累積OBVの差は、`source_start` より前のflowや履歴開始位置に依存していた（未来依存ではない）。通常の丸め差だけでなく、大きな先行flowによる桁落ちで窓内の値が大幅に変わることもある。修正後は値が依存窓内の行だけで決まり、履歴を `source_start[t]` から始めてもbit一致する。数学的な定義・valid mask・source start・available_atは不変だが、新buildのfeature値とDataset IDは変わり得る。保存済みartifactは保存配列のidentityのまま読み込め、新buildと同一Datasetとして再ラベルしない。
- Opt-in `trade_rl.data.features.clocked_overlay.append_clocked_native_feature_groups` は content-verified `market_build_v3` の continuous base Dataset に、明示した複数の上位 native clock（例: 3d / UTC week / UTC month）の価格・出来高特徴量を一括追加する。各groupは元と同じinstrument roster・lifecycle・volume unit・multiplier、完全なtradable native grid、base gridと整合する境界、正規化済みraw配列の期待digestを要求し、既存のevent/publication alignmentを再利用する。baseのactive/tradable/information availabilityも満たす行だけを利用する。feature config digestは設定のみ、normalization digestとDataset IDは実配列・source pinを束縛する。v6/v7 artifact identity/codec、元feature・global feature・資金調達・費用・約定クロック・periods_per_yearを保持し、strict fit scopeに元featureの依存kindを引き継ぐ。外部global overlay、overlay chaining、欠損native bar、funding/cross-asset native features、coarse execution clockは未対応で拒否する。callerが供給したsource pinの真正性・取得許可・venue publicationは別の境界であり、経済実行や学習の認可ではない。
- `MarketDatasetBuilder` のcross-asset feature（relative return、correlation、beta、cross-sectional momentum rank、dispersion）は、public feature specに依存しない**private・非正規化の1-bar log return channel**だけから計算する。public `log_return` columnのnormalization（rolling z-score等）、staleness、重複宣言はcross-asset値を変えず、public one-bar returnの宣言も不要である。channelはfeatureのnative timeframeで、base timeframeならbase行、それ以外（sub-base・super-base）なら必ず既存`MultiTimeframeMarketDataSource.load_timeframe`と共通のnative alignment（regular native clock、raw-series availability、instrument lifecycle、source start/endの検証）を通す。各決定行では、依存するsource rowがすべてその行までにpublishedな最新returnを保持し、そのreturnのclose からの経過時間がcross-asset specの`max_staleness_hours`以内の間だけavailableとする。builderは正確な選択済みnative行indexを内部channelに保持し、経過時間の増減ではなくindexの進行で新規eventを検出する。同じ行はunavailable区間を挟んでも二重に消費しない。各決定行で選ばれた最新closeだけが対象で、同時にpublishされた古いcloseを遡及的に追加しない。relative/correlation/betaは当該行でreferenceと対象銘柄の両方に新規eventがある場合だけ更新する。既存の直接呼出しAPIでindexを省略した場合のage-based推定は互換用であり、遅延eventを完全には区別できない。base OHLCからの補間やavailable-atより前のreturnでの代用はしない。内部returnと選択indexはpublic `feature_names`・保存feature列へ追加しない。旧buildではz-scored public returnやstaleness設定の異なるpublic channelが選ばれ得たほか、ageだけのevent検出で新規公開を取りこぼすことがあった。新buildのfeature値・Dataset IDは変わり得るが、保存済みartifactを新buildとして再ラベルしない。内部生成が成功しても公開されたnative raw sourceと時刻の真正性を独立に証明するものではない。
- `MarketDatasetBuilder`のbase timeframe featureは、物理的に存在する全base行でeventを計算し、各eventをsource window内の行の最大`available_at`でpublishし、native pathと同じpublication-time as-of alignment（最新closeのpublished event、ageはevent closeからの経過時間、`max_staleness_hours`超過でunavailable）で決定clockへ揃える。したがって`available_at > timestamp`の遅延行は、その`available_at`より前のどの決定にも直接・feature window経由・`available_at`伝播経由で使われず、publish後の決定ではwindowの一部として使われる（以前の恒久的な欠損扱いは廃止）。遅延行自身の`information_available`は従来どおりFalse（その行の決定時点では未公開）であり、same-barのglobal return mean/stdは両端closeがその行でpublishedなreturnだけを使う。builder-level fuzz（`tests/data/test_builder_causality_fuzz.py`）はprefix切断と、`available_at >= cut`の全行の変異に対する`t < cut`の不変性を検査する。遅延base行を含むDatasetのfeature値とDataset IDは変わり得る。on-time sourceのOBV以外の単一銘柄base featureの計算は不変。保存済みartifactの値とidentityは維持する。
- scaler、normalization、imputation、feature selectionにfuture情報を混ぜない。
- CandidateSuiteのPPO training preflightはevent-time window `timestamp < fit_cutoff` を保ち、`run_lean_candidate_suite` が使う選択fit symbolのraw bar価格について、inclusiveな `[0, ppo_training_stop_index]` のDataset `available_at` がすべてcutoff以下であることを、Ridge / LightGBM / PPOのいずれかをfitする前に確認する。window末尾はPPO rewardとterminal-settlement reserveの価格を含み、cutoffと同時刻のavailabilityは許す。遅着barを黙って除外してfitを続けず、suite全体をfail closedにする。このguardはCandidateSuite固有であり、cutoff parameterを持たないgeneric `fit_ppo_strategy` の契約は変えない。
- developmentやfinal futureをthreshold/model選択へ戻さない。
- 15分barの行数を独立標本数と解釈しない。
- 同calendar shockを共有する複数銘柄を完全独立標本と仮定しない。

`fit_symbol_indices` はtraining rowの選択だけでなく、**選択featureが依存してよいsymbol universeの情報scope**でもある。content-verified Datasetで全symbolより狭いfit scopeを使う場合、cross-sectional rank / dispersionのように全universeへ依存するselected featureはrejectし、reference-relative / correlation / betaはそのreference symbolがfit scope内にある場合だけ許す。依存kindはfeature名のheuristicではなくDataset build identityのFeatureKindから復元する。source Dataset identityをネストして保持する正式transformでは元build configまで遡って同じ検査を行い、verified identityなのにdependency provenanceを復元できないstrict subsetはfail closedにする。full-symbol trainingは従来どおり許し、identity provenanceを持たないlegacy/synthetic Datasetの互換は維持するが、その経路だけをunseen-symbol isolationの強い証拠にはしない。

このCandidateSuite preflightが検証するのはDatasetが宣言する `available_at` であり、過去のvenue arrivalを独立に証明しない。runtimeではsingle-symbol replay、shared-cash replay、PPO環境が、処理する行のraw-row markについて `available_at[row, symbol] > timestamps[row]` なら、その行を初期帳簿・観測・risk・約定・terminal settlementへ渡す前にfail closedにする。同時刻は許し、`information_available=False`だけでは拒否しない。single-symbol replayとPPOは選択銘柄および実保有中の銘柄を対象とし、shared-cash replayはstrategy rosterの全銘柄を対象とする。unselectedなflat銘柄と未処理のdataset tailは走査しない。直接`MarketExecutor.execute_interval`のtarget admissionも、既存のshape・finite・gross検証を満たす有効targetについて、nonzero target weightと`BookState`のnonzero exact quantityの和集合を同じrow clockで確認し、遅着ならvaluation・reconciliation・注文作成より前にfail closedにする。flat accountのzero targetからpending orderをcancelする処理は、現在markに依存しないため許す。この範囲はDatasetが宣言する行時刻の保護であり、独立時刻のない明示`mark_price`や外部`BookState.mark_prices`、明示`OrderIntent`を実行するAPI、直接`liquidate_at_close`、過去のvenue arrivalを保証しない。full runtime account-mark point-in-time authorityは未確立である。

Dataset identityは内容にbindされ、canonical artifactはdeterministicでなければならない。publication先が既に存在する場合は上書きせずfailする。

Canonical Datasetのidentity-bound feature numericsは `trade_rl.data.features.numerics` を単一authorityとし、scalar `math.log` と固定順序の `math.fsum` を基礎にmean / variance / standard deviation / dot / covariance / correlationを定義する。identityを一致させるためのrounding、quantization、tolerance-based hash canonicalizationは行わない。現行buildは `market_build_v3` と `portable_feature_numerics_v1` をbuild identityへ明示bindし、保存feature dtypeは従来どおり`float32`とする。 1次元の入力検証は最大256要素でnative Python floatへの変換とscalar有限値検査を使い、それより長い入力には既存のNumPy有限値検査を使う。演算時のfloat listへの変換は最大4,096要素に限定し、長い入力は固定順序のiteratorを用いる。 公開portable_sum/mean/variance（stdはvariance経由）と同一窓のmean/variance helperでは、呼出し中に変更されないexact native 1次元float64 ndarrayの256要素以下の入力に限り、C-orderのPython float listを一度だけ作り、従来の有限性検証と固定順序math.fsum、平均・残差二乗和へ再利用する。空sumは0.0、他の空入力・非有限値は従来のfield別例外を維持する。特殊dtype/subclass/sequence/長い入力は元の正規化・検証経路を通し、そこで得たnative配列を後続の公開集計が再検証する契約も維持する。入力の外部同時変更は対象外で、呼出し間cacheは作らない。paired inputは両側の変換・検証後に集計し、積・減算・二乗のscalar演算順序、`math.fsum`、C-orderの`math.log`、例外・feature/build identity契約を維持する。 公開portable_dot/covariance/correlationは、両側が呼出し中に不変のexact native 1次元float64 ndarrayかつ各256要素以下の場合に限り、left/right順の有限性・非空検証に用いたPython float listを再利用する。shape一致の検査は両側検証後とし、内積の積順序、共分散の左右平均と残差積和、相関の左右分散と分散積→sqrt→非zero検査→共分散→除算の順序を維持する。相関の平均は同じ検証済みlistで計算済みの値を再利用し、近似・再結合・呼出し間cacheを行わない。片側でも特殊dtype/subclass/sequence/長い入力なら従来のpaired admissionを保持し、変換副作用後の読取りと後続集計の再検証を変更しない。短い単独集計の適用判定はexact ndarray確認後にsizeを先行検査し、長い入力に余分なdtype検査を行わない。native extensionや新規実行時依存は導入しない。 `LINEAR_REGRESSION_SLOPE` と `TREND_R2` は、各有効窓のlog変換後に初めて同じ長さの中心化回帰軸と固定順序の分母を構築し、1回のfeature event計算内でのみ再利用する。各窓のlog価格平均と偏差・積・残差は従来の順序で当該窓から計算し、R²のfitted値には同じ窓の平均を再利用する。warm-up・欠損・source start・正規化・値のidentityは変更しない。有効窓がなければ回帰軸を確保せず、回帰軸cacheは1窓分の軸と分母だけで、別の呼出しや市場価格を保持しない。 トレンド回帰・実現/上方/下方/volatility-of-volatilityでは、呼出し中に外部変更されない通常のnative float64 close配列とnative int lookbackの標準FeatureSpecに限り、同一呼出し内で直前の有効log窓を1行ずつずらし、新しく入る有限正値のcloseだけ同じscalar `math.log` で計算する。初回・欠損後・不正な新規close・非native入力では従来の全窓`portable_log`を使う。未来のlog値を前計算せず、1窓分を超えるlog cacheや呼出し間のcacheを作らない。価格出来高相関でも、close・volumeの両方が呼出し中に外部変更されない通常native float64配列で標準FeatureSpec/native int lookbackの場合に限り、直前の同じ長さの有効close log窓と下限`1e-12`適用済みvolume log窓を再利用する。各窓でclose→volumeの順に処理し、新しく入る有限値には同じscalar `math.log` とvolume下限を適用する。初回・欠損後・不正close・非有限volumeでは元の全窓演算を維持し、非native dtype/subclass等の入力では両方のlog窓再利用を行わない。負の無限大volumeを下限に置換する従来の挙動・数値例外・警告の順序を維持し、未来行や呼出し間のcacheは作らない。 Parkinson/Garman-Klass volatilityでは、通常FeatureSpec/native int lookbackと安定した1次元native float64価格配列に限定し、使用するhigh/low（Garman-Klassはclose/openも）の全値が有限かつ[1e-100, 1e100]内である場合だけ価格比log窓を再利用する。8,192行単位の安全範囲検査は経路選択のみに使い、未来行の比・logは計算しない。初回・欠損後の有効窓は従来の配列除算とportable_log、連続窓は新規行の同じ除算とscalar math.logを使い、range→bodyの順序・固定順序集計・source_start・公開時刻を維持する。範囲外価格や特殊入力では元の全窓経路を保持し、overflow/underflow・非有限値・数値例外・警告の順序を変更しない。cacheは呼出し内の直前の各窓だけに限定する。 価格出来高相関とcross-asset correlationは、同じ有効窓の縮退判定で計算したpopulation varianceを相関計算に再利用する。標準偏差の閾値・評価順序を維持し、分母は従来どおり`math.sqrt(left_variance * right_variance)`であり、丸め済み標準偏差の積には置き換えない。共分散は従来の固定順序portable reductionで計算し、窓を跨ぐmoment cacheやbetaの閾値変更は行わない。 cross-asset correlation/betaの標準FeatureSpec/native int lookback/min_periodsでは、同時に新規選択されたasset/reference return pairを銘柄別のowned float64履歴へ格納する。履歴は最初のpair消費時に生成し、必要に応じてlookback上限まで幾何的に伸長し、満杯時には古いpairを1件除いて時系列順を維持する。集計時は初期化済みprefixのviewを当該窓内だけ借用し、tuple listからの全窓ndarray再構築を避ける。未消費銘柄に履歴配列を確保せず、過大lookbackでも事前に全窓を確保しない。特殊Spec・int subclassは従来のlist経路を使い、reference-first variance、degenerate時のbeta skip、portable covariance/correlation、数値検証・選択event identity・source ageを維持する。 このowned pair windowではreference varianceの平均（correlationではasset varianceの平均も）を同じ窓の共分散に再利用する。reference-firstの有限性・分散評価とbeta縮退時のasset未検証skipを維持し、beta非縮退時は従来のcovarianceのleft/right検証後にasset平均を求める。correlationは両側の分散検証済みの同一窓に限って両平均を共有し、共通の固定順序scalar covariance kernelと従来の分母を使う。公開portable関数の変換・検証経路、特殊Specのlist経路、窓を跨がない契約は維持する。 同一reference event内では、銘柄ごとに連続消費したreference eventの個数を追跡し、現在のpair window全体がその連続suffixに含まれる場合に限って、同じ窓長のreference平均・分散を共有する。窓長や時刻の一致だけでは共有せず、欠落eventが窓外へ出るまでは個別に集計する。共有対象の最初の銘柄で従来順に正常終了したmomentだけを当該event内で再利用し、asset側の集計・例外順序・beta縮退時skipは維持する。event間のmoment cacheは作らず、状態は銘柄数に比例し、特殊Spec/int subclassの従来経路を変更しない。 beta非縮退時のowned pair covarianceは、両側が同形の非空1次元native float64で256要素以下かつnative floatのreference平均を持つ場合に限り、left/right順にfloat listを一度ずつmaterializeして従来と同じ有限性検証を行い、asset平均と共分散の固定順序scalar集計に再利用する。両側の検証後にasset平均を評価し、同一の共分散kernelと分母を維持する。長い窓・特殊dtype/subclass・非適格shape等は従来のpaired validation経路を保持し、公開portable関数の入力契約とbeta縮退時のskipを変更しない。 横断的momentum rankは通常の有限native float64の1次元sampleで安定sort後の隣接同値runのみを処理し、従来の入力順とportable meanで同順位を平均化する。二度目のunique sortと全groupごとの走査を避け、非有限・非native・subclass等では元のunique経路を維持する。選択event・source age・rankの正規化式・identityは変更しない。 通常FeatureSpec/native int lookback/min_periodsの横断的momentumでは、選択eventから既にnative floatとして所有する履歴の当該窓が256要素以下なら、従来のscalar有限性検証と固定順序のmath.fsumを直接適用してndarray/listの往復変換を避ける。warm-up・履歴の更新順・検証/例外の順序は従来どおり。257要素以上の窓、特殊Spec/int subclassは従来の入力検証・集計経路を維持する。公開portable sumは所有済み履歴のprivate helperと異なる入力境界を維持し、通常の短いnative配列のみ上記の検証済みlist再利用を許す。 銘柄間featureの公開後carryでは、通常native float64/boolの1次元配列・非減少ns clock（NaTなし、全幅がsigned int64以下）で最大65,536行、有限値かつage/上限が安全なbinary64演算範囲の場合に限り、現在prefixの最新event/inactive reset indexをprefix scanで求める。inactive行で所有eventを失い、整数ns差の後にfloat64化、従来の除算・初期age加算・staleness上限・1e-12許容境界を維持する。極端値・特殊dtype/subclass・長い配列等では元のscalar経路を使用する。経路選択以外で未来行を利用せず、公開時刻・availability・identityを変更しない。 Bollinger position/bandwidth、volume/funding z-score、rolling z-score normalizationの通常native float64配列では、当該窓の平均をpopulation varianceとfeature値で共有する。標準偏差は同じ固定順序の偏差二乗`math.fsum`とscalar sqrtから求め、最大4096要素のfloat listを同じ窓内で再利用し、それ以上ではiteratorを使う。従来のmean-first/std-firstの検証優先順位・縮退閾値・依存範囲を維持し、非native dtype/subclass等の入力は元の評価・scalar読出し順序を使う。窓間で平均や分散を持ち越さない。 共通の完全窓判定は現在行までの連続usable区間の先頭indexを走査中に更新し、native intの窓開始indexがその先頭以上かで判定する（現在行がusableで窓終端が現在行の場合）。窓マスクを毎回走査せず、欠損・inactive行で区間先頭を更新する。非nativeのslice indexには従来のslice検査を維持する。`VOLUME_ZSCORE` 等の部分窓・個別warm-up契約は変更しない。 OBV以外の共通window featureでは、close・volumeがnative float64の通常ndarray、closeが有限非負、volumeが有限の場合にだけ未使用のsigned OBV flow前計算を省略する。全入力の有限性等は実装経路の選択だけに使い、feature値・有効窓・publicationには反映しない。OBV各kind、非native dtype・subclass・その他の入力には従来の連続usable区間内の計算を維持し、数値例外・警告の契約を変えない。

このportable contractは、同一code・config・sealed sourceから構築した完全Datasetについて、現行のUbuntu x86_64 hosted runner上の複数AMD EPYC系と複数Intel Xeon系で `features`、`global_features`、normalization digest、Dataset IDのbit-exact一致を実証済みである。一方、任意のARM、任意libm、任意platformまでの普遍的なbit-identical保証は主張しない。historical `market_build_v2` artifactは書き換えず、current readerでそのidentityのまま読み取れる互換を維持する。

## Strategy contract

Strategyが返すlogical intentは小さく保つ。

```text
SHORT
FLAT
LONG
```

Strategyの責任:

- entry
- hold
- exit
- reversal
- signal / forecast / policyに基づく経済判断

同じLONG→LONGまたはSHORT→SHORTなら、価格変動でweightがdriftしただけを理由に毎decisionでtarget weightへ戻さない。標準は**quantity-preserving hold**であり、intentが変わった場合かhard riskがde-riskを要求する場合にquantityを変える。

`strategies/rules/trend_stop.py` の`TrendStopPortfolioPolicy`は、完了barだけから導いたprior-window Donchian channelとWilder ATRで、risk budget（既定は口座の0.5%をstop距離で割ったweight）をsizeしたlong/short targetと、保有中のexact-quantity HOLDを返す。stopは決定時点の完了barのlow（long）/high（short）がstop levelに届いたとき（favourable extremeを先に反映）に出口targetを返すdecision-layerのruleで、注文はnext openで既存の約定・cost・funding・accounting経路を通る。gapはそのまま受け、stop価格での約定は作らない。発動したstopは反転より優先され、約定が参加率上限で部分的でも、positionがflatになるまで毎decisionで出口を再提案し（価格がstop levelを上回って戻っても）、その間はどちらの方向にもentryしない（反対signalのreversalも含む）。1 positionにつきstop eventは1件である。stop価格より良い約定の価格改善はstudy側のhaircutが損益から除く。engineのorder lifecycle、`PreTradeRisk`、既存strategyとdefaultは変更しない。pending注文を保存しないため、`order_latency_bars >= 2`は有効なstressではない。

`strategies/portfolio_adapter.py` は、exact built-in `ConstantIntentStrategy`、
`TrendIntentStrategy`、`RidgeForecastStrategy` だけを、固定symbol/feature rosterと
有限な`(0, 1]`範囲の明示per-symbol intent budgetを持つnumeric `PortfolioPolicy` adapterへ
接続するopt-in pathである。各snapshotの`exact_quantities`から実filled sideを導き、
current weight / quantity、current rowとbudgetを既存`StrategyObservation`へ渡して、
SHORT / FLAT / LONGを`-budget / 0 / +budget`へ写す。cash armには固定rosterの明示zero-target
policyを使える。全snapshotとroster/window contextはstrategy callback前に検証し、
callbackまたはoutput失敗がsymbol走査の途中で起きたadapterはpoisonされ、後続proposalを
返さない。factoryはadapter内でdistinct instanceを返す必要があり、比較orchestratorは各armの
ためにfresh instanceを構築する。このadapterはarm間の共有を検出しない。strategy factoryは
caller codeでありprovenance/sandboxではない。

このadapterはlegacy replayのcached target、minimum-hold、pending-aware intent、
exact-quantity HOLDを再現せず、任意の`SingleSymbolStrategy`やsubclassにも対応しない。
それらのsemanticsが必要ならdirect `PortfolioPolicy`を実装する。native sessionは同じ
BookState/MarketExecutorでrisk、order reconciliation、fill、cost、accountingと終端処理を
引き続き行う。Ridgeの`one_way_switch_cost`はintent選択のproxyであり、ledger feeを変更しない。

`strategies/allocation/` は同じ`PortfolioPolicy` seamへ、forecast sourceが供給するper-symbolの期待単純収益から費用控除後のtarget weightを作るallocatorと、等weight buy-and-hold対照を追加する。`CostAwareAllocationPolicy`は各scheduled decisionで`mu.w - (gamma/2) w'Sigma w - sum_i c_i |w_i - w_cur_i|`（`|w_i| <= w_max`、`sum|w| <= gross_max`、任意でlong-only）を許容誤差内で解き、KKT最適性certificateが通った解だけを採用する（通らなければHOLD）。L1 costがno-trade regionを作り、`min_trade_fraction`未満の変更は`hold_current_quantity_symbols`にする。Sigmaはdecision時刻以前の日次mark価格のEWMA共分散を対角へshrinkしたもので、未来barは使わない。decision schedule以外のbar、forecast/共分散/solverの失敗、口座終端では全symbolをHOLDし、黙ってtradeしない。account・P&L ledger・fill・feeは持たず、既存のshared portfolio sessionが所有する。`forecast_source`の中身（モデル・fit・provenance）はこのcontractの外にある。この実装はsoftware seamであり、経済結果やprofitability evidenceではない。
このstrategy wrapperはjoint PPO learner、training parity、Dataset/profile/fit provenance、
経済的比較やprofitability evidenceを作らない。

Canonical replayは各`StrategyObservation`へoptionalな`intent_gross_budget`と`same_intent_target_weight`を渡す。後者はbudgetがある場合だけ有効で、cached desired quantityを現在のmark/equityで表したweightである。`one_way_switch_cost`を設定したRidge / LightGBM adapterは、budgetがある場合に`CostAwareForecastIntentController.decide_for_position`を呼び、signed filled quantity（quantityが`None`ならcurrent weight）の符号からactual sideを求める。candidateは`[actual side, actual sideからのbaseline hysteresis proposal, FLAT]`の重複を除いた順序で比べる。candidateのtarget exposure `a`は通常`intent * budget`だが、candidateがlogical `current_intent`と一致しhintがある場合はcached weightを使う。従ってsame-intent holdは価格変動後の旧targetへ不要な再約定を要求せず、partial fillやpending residualは`current_weight`からcached targetまでのturnoverとして残る。direct callerも同じmethodを使えるが、返すのは`PositionIntent`だけで、fillや会計は行わない。

各target exposure `a`のutilityは`U(a) = a*expm1(f) - c*abs(a - w)`で、`f`はlog forecast、`w`はactual weight、`c`はone-way costである。選択はutilityが厳密に高い場合だけ置き換えるため、tieは先のcandidateを維持する。minimum-hold中およびunlock decisionではhintを渡さず、既存constraintがquantity holdとnominal target resetを制御する。pairwise比較はtarget間のturnover傾斜をboundedな相対値として求め、`log1p`と比較する。`1 + c*k`がfloat精度で0へ潰れる境界だけexact binary-rational fallbackを使い、正のgapを保持する。相対値は比較のためだけに使い、actual weightやcached targetをclipしない。任意の部分数量を連続最適化するものではなく、選択後には通常のhard-risk projectionとexecutionが適用される。`intent_gross_budget=None`の直接callerは従来のintent-based controller経路を保つ。

Split changes the units of both the filled book and the cached strategy proposal.
PPO training, single-symbol replay, and shared-cash replay rebase the proposal by
the processed split factor, including any unfilled entry remainder. A same-side
hold therefore keeps split-adjusted exposure rather than trading back to an old
unit count. This unit conversion does not replace a pending proposal with the
actual partial fill or bypass hard risk.

### PPO Observation v2

初回canonical real-data M2で使うteacher-free PPOのpolicy observationは、fit-scope leakageを避けるため最小のcausal contractへ固定する。tensor順序は次である。

1. selected local feature values
2. selected local availability / finite mask
3. selected normalized local feature staleness
4. current intent
5. current weight

unavailableまたはnon-finiteなlocal valueは0へmaskする。stalenessはselected featureと同じ順序で`[0, 1]`の正規化値を渡し、unavailable featureは最大stalenessでなければならない。PPO v2はstalenessが欠けたobservationをfail-closedにする。一方、`StrategyObservation`はPPO専用型ではないため、既存のrule/forecast/control caller向けconstructor互換を維持し、generic contractではstaleness省略を許す。canonical replayとPPO environmentは実datasetのstalenessを明示的に渡す。

初回M2のpolicy tensorにはsymbol IDを入れず、dataset-global featureも入れない。現行`MarketDatasetBuilder`の`active_fraction`、`tradable_fraction`、`market_return_mean`、`market_return_dispersion`はdataset全symbol universeから集計されるため、fit symbol subsetだけでPPOを学習するStudyで使うとfit-scope外symbolがtraining observationへ間接混入し得る。このためObservation v2のglobal rosterは明示的な空集合である。global regimeを将来試す場合は、fit-scope外evaluation symbolを含まないreference universeを事前固定した別Controlled Factorとして扱う。

Observation contractは暗黙のimplementation detailにしない。新規Candidate Runと新規Studyのresolved configはObservation schema、staleness利用、空のglobal rosterをsemantic identityへbindする。execution economics、reward、action、risk、PPO network architectureはObservation v2のpolicy inputへ追加しない。

### PPO Observation v3 and minimum-hold treatment

Observation v3 keeps the v2 tensor prefix and appends
`min(position_age_bars, 504) / 504`. Age comes from the actual signed filled
quantity, not the last requested action. The first nonzero fill starts an
episode at age 1; partial/no fills and same-side changes advance age once per
completed hourly interval; actual flat resets it to 0; a sign crossing starts a
new episode at 1. For the hourly comparison, `minimum_hold_bars=H` unlocks
voluntary target intents at `age >= H`, counting the first filled interval as
age 1. The freshly trained H=0 baseline uses the same v3 observation.

While locked, a raw FLAT or opposite-side intent is recorded as requested but
maps to the current filled side and exact signed quantity. This cancels any
unfilled order remainder and prevents new exposure during the lock. At unlock,
the current intent is reapplied even when it matches the held side, so a partial
entry does not remain stuck at its earlier fill size. Hard-risk projection runs
after this voluntary-action constraint and can always reduce or flatten. PPO
training info and replay decisions retain requested/effective intents,
suppression/unlock flags, and suppression counts; new candidate artifacts
record those counts. SB3 still samples its ordinary three-action distribution
and retains sampled actions/log-probabilities. The constraint changes the
environment transition, not the economic action contract.

Minimum-hold duration requires Observation v3. A duration Study binds the same
v3 observation, terminal settlement, explicit `PreTradeRiskConfig`, Dataset,
execution overlay, capital, and evaluation window for its H=0 baseline and all
candidates. New `resolved_run_config_v5` and `lean_candidate_result_v6`
identities bind these values; H alone is the `PPO_MINIMUM_HOLD` factor. The
explicit risk config is shared by PPO training and every strategy replay. A
drawdown stop at 0.20 is a hard pre-trade guard, not a guarantee that a price gap
or terminal move cannot exceed 20% realized drawdown.

Run Core also binds a strict positive-integer
`supervised_forecast_horizon_hours` (default 24, at most 2,562,047 hours so the
exact duration fits signed `datetime64[ns]`) for both Ridge and LightGBM.
The shared training-set builder uses that exact elapsed-hour endpoint and only
admits labels that mature strictly before `fit_cutoff`; fitted strategy names
include the horizon. `resolved_run_config_v6` and candidate result schemas v8
(per-symbol) / v9 (shared-cash) persist the selected value. This is a per-run
capability: canonical Studies remain fixed to 24 hours and reject another value
before Dataset resolution or candidate fitting. It adds no controlled factor,
paired-comparison authorization, PPO behavior change, or economic claim.

`run_shared_cash_replay` is a separate multi-symbol evaluation boundary. Each
symbol has one fresh strategy instance, all instances observe the same pre-trade
portfolio snapshot, and their complete target vector passes through
`simulation.native_transition.execute_native_target_transition`, which applies
the shared `PreTradeRisk` then advances the canonical `MarketExecutor` once per
interval. `current_weight` is measured
against the single portfolio value. Its optional `minimum_hold_bars` can be one
common duration or an ordered per-symbol vector; age advances from actual signed
fills, the locked target is rebound to the exact filled quantity, and risk
projection still runs afterward. Optional terminal settlement reserves the
latency-aware close interval and sends a portfolio-wide flat target through the
same risk and execution path. For the numeric portfolio-policy replay and
`SharedPortfolioSession`, optional `terminal_reserve_bars` explicitly extends
that reservation: it must be a native integer, settlement must be enabled,
it must be at least `order_latency_bars + 1`, and at least one actor interval
must remain. Both owners use the same index resolver. The actor stops at
`stop_index - terminal_reserve_bars`; only the existing native settlement path
advances the reserved tail, even when the account is already flat. Omission
preserves the previous default, and an explicit reserve must be bound by the
caller's frozen protocol. This is not a guarantee that an illiquid book
settles, or permission to execute Task18 market data. In this explicit
terminal-only step, an
`emergency_flatten_mask` covers nonzero holdings in the selected strategy
roster, so ordinary `max_turnover` does not scale down the requested close;
ordinary strategy decisions continue to obey that turnover bound. The target
still passes through the configured hard-risk and execution stages. Venue
rules, available liquidity, fill capacity, fees and pending-order handling are
unchanged: if they prevent a full close, the actual residual quantity or active
order remains visible and exact-flat validation still fails. This includes the
venue minimum notional: no argument or entry point waives it, so a holding that
decayed below it stays a position. The study ledger reconciliation
(`trade_rl.evaluation.ledger_reconciliation.reconcile_ledger`)
records such a residual as terminal dust (symbol, exact quantity, notional, reason
`below_minimum_notional`) only when the engine itself rejected its terminal close for
`below_minimum_notional` (every non-submission order event of the symbol on the
final interval carries that reason; a residual left open for any other reason, such
as no liquidity or a participation cap, is never dust whatever its mark value), and
values it at mark minus the modelled exit cost
(fee, venue taker fee, spread and impact from the same cost model, with the
executor's capacity-volume basis for participation). The hypothetical close must
fit both quote and native quantity pools under the processing-row participation
limit and open-segment fraction; impact uses the larger participation rate. An
unobserved previous reference in causal mode supplies no capacity. The equity
path used for metrics is reduced by that cost, so an exit that could not happen is
never credited. `terminal_flat` stays false, `terminal_dust_only` is true when
every residual is such dust, and the reconciliation passes when cash and the
dust-adjusted equity reconcile; any other residual, or dust that cannot be valued
because no cost model was supplied, still fails. Duration/settlement
runs emit shared-cash ledger schema v2, including requested/effective intents,
per-symbol ages and quantities, and suppression/unlock evidence; calls without
those options retain v1 ledger shape.
This replay capability does not make the existing per-symbol PPO training
environment a joint portfolio learner, and does not change the independent-account
meaning of the currently frozen v1 Study.

Gym learning rewards never credit an unsettled terminal residual at a free
mark. When `SharedPortfolioGymEnv` (and `PPOTradingEnv` with
`settle_terminal_position=True`) ends an episode with nonzero exact
quantity left after the reserved settlement, `trade_rl.simulation.terminal_residual`
values a hypothetical exit at the final processed row and the terminal
reward deducts it. The exit cost is the residual's gross mark notional times
the cost multiplier times (fee + venue taker fee + full spread +
impact x sqrt(participation) + expected `|N(0, slippage_std)|` slippage with
its tail multiplier), using the dataset row rates and the executor's
capacity-volume basis. Participation is the larger of the mark/open notional
over the quote pool, and the quantity over the native pool, and is not capped
at the participation limit, so an oversized residual pays extrapolated impact.
The valuation reuses the actual executor's effective lot and minimum-notional
rules (including a source-profile reduce-only exception), profile quantity
bounds, rounded open price, and the canonical liquidity allocator. If no
positive market reduction is feasible under these rules at the final row
(inactive, untradable or side-restricted symbol, zero or unavailable capacity,
non-positive participation limit, or no admissible lot/notional), the whole
gross mark notional is written off. This is a hypothetical fresh capacity
pool, not the already consumed remaining liquidity or an actual fill. The terminal transition stays
`terminated=True, truncated=False` (no bootstrap from the zero terminal
observation), but it is not a successful settlement: `settlement_complete`
and `objective_endpoint_valid` stay false, `terminal_state` reports
`settlement_status` (`complete`, `unsettled_residual`, `unsettled_orders`,
`economic_termination`), `terminal_residual_exit_cost`,
`settled_portfolio_value` and the per-symbol `terminal_residual` payload
(schema `terminal_residual_exit_cost_v1`), and the episode journal records
them. The raw book, its `portfolio_value`, the decision trace equity and the
evaluation ledgers are unchanged; this is a conservative modelled reward
penalty, not a fill, a venue quote or a ledger adjustment. Fully settled
episodes have zero residual cost and unchanged rewards. Rewards of previously
trained checkpoints on unsettled episodes were overstated by the residual's
exit cost; they are not rewritten and are not comparable with new runs.

`run_shared_portfolio_replay` is the opt-in batch consumer over the
simulation-owned `SharedPortfolioSession`. It invokes one
`PortfolioPolicy.decide_portfolio` for each eligible native decision row. The
session retains the exact returned `BookState` and one `MarketExecutor` across
calls, advances its native index once per target, and uses the existing
`execute_native_target_transition` for hard risk and execution. Its public
account view is a detached clone, and evidence collection remains in evaluation.
`strategies/portfolio_observation.py` builds the detached snapshot from the
current `MarketDataset` row, `BookState`, active-order tuple, risk config, and
decision window; evaluation passes those source-owned inputs without giving the
strategy an executor or evaluation config. The complete symbol-ordered numeric
target vector is validated before a native transition can mutate execution
state. The snapshot copies only the current `StrategyObservation` row,
primitive account facts, active-order quantities/status/timing and available
order price context (`limit_price`, `stop_price`, and
`submission_reference_price`), and risk-limit scalars into tuples and immutable
values. Snapshots built through the current observation builder carry the
source intent's price context; directly constructed legacy pending-order
snapshots may leave all three price fields `None` and are explicitly incomplete
for price-aware consumers. The snapshot does not include the
`MarketDataset`, executor, risk or book objects, opaque order IDs, or future
rows. Cash is reported as raw account
cash, not as free or reserved cash, so this input is not a complete Markov account
state. An explicit exact-quantity HOLD is accepted only when its target exactly
matches the current book weight, and it survives only if hard risk leaves that
weight unchanged; the normal executor then cancels any residual order while
preserving the signed filled quantity. Reconciliation applies that cancellation
before processing the next execution interval, so an unfilled remainder cannot
fill in that interval after a HOLD decision. The actor cannot request the terminal
emergency-flatten mask. Policy calls stop at the existing latency-aware agent
boundary, after which the session reserves terminal intervals for its existing
risk-owned emergency-flatten path. A failed observer/transition consumes the
session because executor state may already have advanced; it cannot be retried.
The raw-v1 codec's `account` matrix columns are exported as `ACCOUNT_FIELDS`
(`quantity`, `weight`, `mark_price`, `contract_multiplier`). Its 21-column
`active_orders` matrix supports at most one order per symbol and rejects
out-of-roster symbol indices. Optional limit, stop, or submission-reference
prices use their existing presence flags; absent values are encoded as zero
with a zero flag. This keeps all-`None` legacy snapshots encodable without
inventing missing price facts.
This numeric path defaults to `shared_cash_portfolio_replay_ledger_v1`.
An explicit increasing tuple of native fine-bar `actor_decision_indices`
requires terminal settlement and calls the actor only at those rows.
`SharedPortfolioSession.advance_without_new_intent` advances every other
actor-window row without a fresh policy target. It uses deterministic,
unlevered cross-margin MARKET with previous-bar capacity. One compatible
native GTC order per symbol may continue with its original ID, submission,
eligibility and exact residual (including repeated no-fill observations).
The decision-close risk check uses current holdings and the residual endpoint
at current marks/equity, rounding residual exposure outward, and also the
simultaneous maximum absolute exposure of each symbol's current and endpoint
weights, since independent fills may transiently increase gross. The existing
risk owner must leave all three vectors unchanged; otherwise ordinary exact
HOLD/cancellation and hard-risk correction take precedence. With no active
order, the ordinary risk-constrained HOLD path applies. This conservatively
checks continued orders at decision close; it does not guarantee future-open
exposure, venue reservation or the order in which simultaneous fills occur.
Native fill admission, actual quantities, partial remainder/expiry, carry,
fees, risk-owned terminal flatten and observer failure poisoning remain with
the existing executor. Scheduled actor calls still use normal target
reconciliation, including explicit HOLD cancellation or replacement.
The actor snapshot window/countdown still counts fine intervals, not sparse
calls. Opt-in `shared_cash_portfolio_replay_ledger_v3` binds the planned
schedule and observed actor indices; dense pre-terminal decision rows label
non-actor steps as continued, risk_fallback, or hold (a HOLD request can still
be constrained by hard risk). It does not combine with v2 exposure evidence
or admit v3 into the existing pinned v1 artifact readers. V3 uses separate
continuation-decision and scheduled-ledger DTOs; the old dataclass field
sets and serialized v1/v2 records remain closed. Legacy intent ledger bytes
remain unchanged. This seam does not change PPO's
training/checkpoint contract or establish an economic result.

The offline `evaluation.replay_exposure.audit_account_exposure_from_ledgers`
accepts a caller-identified tuple of distinct account IDs and independently
pinned canonical v2 exposure ledger bytes. Reuse the existing digest, schema,
dataset/policy, ordered roster, row index/clock, exact quantity, native mark
valuation and cash-plus-position equity validation. Require every account to
cover the full same unterminated window, with identical row timestamps, marks
and contract multipliers, and positive individual pre-interval equity.
Per row, gross notional sums the absolute native marked position values of all
account/symbol pairs; netted gross first sums signed values by symbol across
accounts; signed net sums all signed values. Divide each by combined equity,
never the unweighted mean of account leverage. The sums and ratios use exact
rationals of the represented binary64 native position values and equity;
reject overflow or a nonzero result that rounds to zero. Include terminal-reserve pre-interval rows, but not final post-interval
holdings or intrabar peaks. The existing single-account mean retains its frozen
nearest-quantity reporting formula and terminated-prefix behavior. The caller
owns account distinctness, common quote unit and external pin authenticity;
equal content alone is not proof of the same or different account. This is
read-only observation, not a second accounting book, an order or exposure
control, a shared margin model, an economic result, or live authorization.

`evaluation/runs/portfolio_family_comparison.py` is an opt-in in-memory
coordinator for four fixed families: explicit cash, built-in Trend, a
caller-pinned Ridge artifact, and a verified joint-PPO inference bundle. It
loads and validates the paired Dataset, Ridge binding, PPO bundle, roster,
window, and shared configuration before starting any native arm. The PPO Gym
is validation-only and is not reset or stepped. Each arm gets a fresh policy,
risk controller, `SharedPortfolioSession`, and ledger while sharing the same
Dataset and immutable execution/risk/profile configuration values. Every arm
uses terminal settlement and ledger capture. Raw early termination and
insolvency remain visible in the outcome flags. An optional completion observer
receives each outcome immediately before the next arm begins; callback failure
or a later arm failure propagates without starting subsequent arms. The
coordinator does not reserve attempts, persist results, fit models, select a
winner, or establish research or profitability evidence.

`evaluation/runs/portfolio_family_attempt.py` is a separate opt-in filesystem
wrapper around that comparator. It reserves one attempt root, records declared
identity and before/after provenance, and persists each raw family outcome in
the comparator's completion callback before the next family begins. It then
publishes and strictly reloads the result before writing the completion marker;
the public attempt loader accepts only a complete, nonfailed root. A failure
record retains the phase and already completed family rows, while the native
executor and ledger remain the sole financial-state owners. The wrapper records
failure phase and earlier rows when its failure journal is writable; if that
journal write also fails, the original exception remains primary and the
secondary write error is attached as an exception note. This local write-once
boundary is not a global retry budget and adds no fit, winner selection,
research approval, or profitability evidence.
If the comparator raises inside a family before its completion callback, that
callback does not expose the in-flight family's partial native ledger; the
failure record therefore contains only rows delivered by earlier callbacks.
It does not infer a zero count for the unfinished family.

`strategies/rl/portfolio_transform.py` owns opt-in preprocessing for the joint
Gym Dict. Its versioned payload binds the raw/transformed layouts and
Dataset/objective/clock/risk/execution context. Local features use the existing
PPO normalizer; global feature scale statistics are fitted only on
`[start_index, agent_stop_index)`. The account mark channel is
`log(mark_t) - log(mark_start_index)`, anchored on the fit-start row's mark and
serialized per symbol. Every decision the transform serves is at or after that
row (forward runtimes start at or after the training stop), so the channel uses
no later price. Transform schemas `*_observation_transform_v1` centred it on the
mean log mark over the whole actor fit window, which leaked the in-window future
price path into every training observation; v1 payloads (and transformed
observation schema `shared_portfolio_dict_transform_v1`) fail closed on load,
so their checkpoints and bundles must be refit and retrained. Environment and
runtime binding validation require the serialized anchor to equal the Dataset's
fit-start mark. Availability masks remain
explicit, account and active-order notionals use fixed initial capital, while
the dimensionless maintenance-margin rate remains a rate. UTC nanoseconds are
differenced before conversion to floating point. Loading serialized transform
parameters requires an independently retained expected digest; this detects
payload changes but does not prove authorship or fit provenance. Raw validation
also checks risk flags and order-index fields against their declared types. The
wrapper preserves native rewards and termination facts, uses absorbing padding
after termination, and records then poisons itself if transformation fails after
a raw step may have advanced. This does not make observations a complete account
state, synthesize free/reserved cash, refit on evaluation rows, train a policy,
or change legacy PPO behavior.

`PortfolioRuntimeExecutionScenarioV2` is the typed declaration used by a
separate opt-in scenario inference path. The v2 loader requires the typed
declaration and external scenario digest, all existing bundle/context/checkpoint
pins, and a separately expected current scenario-source digest. Before PPO
deserialization it validates that the declared base execution policy matches
the fitted context and the transform's existing execution-config digest, while
the runtime policy matches the actual forward `SharedPortfolioGymEnv`. The
versioned runtime binding retains both execution identities, the original fit
and actor-stop window, the runtime bound/window/actor stop, and scenario,
checkpoint, context, transform, and source identities. Fit statistics and
checkpoint bytes stay unchanged: the training actor stop uses base latency,
while runtime clock/order features and the native terminal reservation use
runtime latency. A dedicated v2 observation wrapper checks the actual runtime
environment before reset, each native step, and observation transformation;
it poisons itself after a failed post-step transform. The v1 loader, binding, payloads, and strict full-cost
matching remain unchanged; no compatibility bridge admits older selected
source/runtime checkpoints. Selected source manifests are direct-owner records,
not a complete transitive source or in-memory-code proof. The explicit
`portfolio_family_scenario_replay_v2` evaluation entry now wires this loader
into four actual native arms under the scenario's runtime cost configuration.
The v2 coordinator rechecks its scenario digest and current source digest, then
validates the loaded PPO policy's bound runtime environment before each arm and
before each completion observer. A mismatch stops before the next arm or before
an observer receives the completed outcome; the strict v1 entry leaves this
private boundary check unset.
The in-memory entry remains separate from the opt-in
`run_four_family_portfolio_scenario_attempt_v2` one-shot local wrapper. That
wrapper records a versioned external identity, started marker, before/after
provenance and scenario-source records, and each existing native family row
before starting the next arm. A strict result reload checks the caller-held
identity and expected result digest before completion; failures retain the
primary error and rows already written. This is software-integrity evidence:
it does not select a numeric stress recipe, repeat native accounting, alter the
v1 artifact schema, or establish economic validation, profitability,
unused-period approval, or live eligibility.
`PortfolioPolicySampleJournal` is a separate opt-in SB3 forward-hook recorder.
It stores actual policy forward inputs, sampled action codes, the returned joint
log-probability, and critic value before the caller advances the environment.
Each sample-v2 row also records the forward batch size and actual action/value/
log-probability tensor dtype and full batch shape, without changing the saved
action or scalar values. Attachment requires empty policy-local and global
forward-hook layouts; those layouts and their dispatch flags are frozen after
attachment. Any later change fails closed before a sample is written, preventing
a replacing hook from silently changing what SB3 receives. Caller-declared
context, transform, and policy-version labels are not Dataset, weight, or
checkpoint-lineage attestations. The recorder does not store optimizer updates
or join policy samples to native financial transitions, and it leaves legacy
PPO defaults and serialization unchanged.

`run_scripted_shared_cash_replay` is an opt-in evaluation seam for fixed action
sequences. It validates every symbol schedule before execution. `None` means no
new actor decision and keeps the cached target and pending order progressing;
`HOLD_QUANTITY` derives the side from the actual signed book quantity, cancels
any remaining order, and carries the book's exact quantity through reconciliation
only while the post-risk weight still equals the current book weight. Risk-driven
shrink or flatten remains effective. The strategy protocol and shared-cash ledger
schemas are unchanged.

Adaptive rule exits use the optional `StrategyObservation.gross_position_return`
provided by canonical replay. Replay derives it from the actual average entry
fill price and the current bar-close mark, signed by the filled position. It is
a gross mark-to-fill return: fees after entry, funding, and borrow are excluded.
Replay also supplies the exact `current_position_quantity` from the filled book.
Adaptive state follows that signed quantity rather than `current_intent`, which
records the last effective target and can already be FLAT while a missed or
partial exit leaves the book invested.
Take-profit, stop-loss, and trailing thresholds are checked at a decision bar
close. A trigger sends a flat intent to the next eligible execution step and
remains latched until the filled quantity is actually zero, including through a
partial or missed fill and a mark recovery below the trigger. Protective exits
bypass the voluntary minimum-hold constraint.
Latency, gaps, liquidity, and costs can move realized results past the threshold;
these triggers do not guarantee a profit or cap a loss.

New Observation-v3 Candidate Runs that include the shared-cash PPO replay use
`lean_candidate_result_v7`. The artifact binds the combined return series,
terminal cash / quantities, active-order and settlement state, and versioned
shared-cash ledger digest; loading recomputes return and maximum drawdown from
the return series. This provides the v2 Study's single-account comparison input
while preserving v1 per-symbol selection semantics.

### Opt-in dynamic signed exposure actions (M1)

`ExposureActionGrid` in the pure strategy-layer portfolio codec declares an ordered symbol roster and an ascending, finite tuple of signed notional/equity target weights per symbol, including both directions and exactly one zero. Code 0 is the existing quantity-preserving HOLD; codes 1..N select the corresponding signed target, not an exchange account leverage setting. The legacy four action codes and their fixed target weights remain unchanged when the grid is absent. An explicit grid permits asymmetric long/short maximum targets and different action counts for each symbol. The grid binds the maximum absolute target weights and must fit the explicit cross_strict execution and hard risk limits; actual joint gross exposure, fees, fill admission, quantity-preserving HOLD, and terminal settlement still belong to the existing native owners. No risk or margin constraint can be bypassed by a policy action.

`SharedPortfolioGymEnv(..., exposure_action_grid=...)` uses the same numeric proposal mapping for training and frozen-policy inference. The grid is immutable and its symbol, execution, risk and action-space binding is checked at construction, reset, fit, runtime admission and action validation. The dynamic-exposure training-context schema is separately versioned for each supported clock family and binds the entire grid into the declaration digest, financial context, and policy layout. The selected source-runtime roster also includes margin, order admission/reconciliation and terminal residual owners. The PPO sample journal validates each symbol's declared code range; the episode manifest records the actual grid. Bundle loading checks the exact grid and action space before deserializing a checkpoint. Same-shaped but different target grids and legacy/dynamic mixing are refused. The observation layout is unchanged because the underlying signed-notional account observation schema is unchanged. Existing scenario-v2 inference rejects dynamic exposure and tiered margin until its own contract is extended. The explicit product-account wallet/credit and persistent reservation APIs are not yet the account used by this Gym path; bridging those APIs into Gym/replay remains a separate task. Synthetic software validation does not establish profitability, market suitability or live authorization.

### PPO training layout

`fit_ppo_strategy(normalize_features=True)` explicitly fits one immutable
local-feature standardizer on finite/available training decisions in the selected
symbol/window scope. Each symbol contributes equal total weight per feature;
the pooled variance includes between-symbol mean differences. Scales at most
1e-12 use 1; clipping and online statistic updates are absent. Both layouts and
the returned strategy share that fitted transform. Missing inputs stay zero,
and masks/staleness/intent/weight keep their v2 semantics. The default remains
the raw v2 encoder and persisted default observation payload.

Persisted PPO inference must bind feature semantics as well as model bytes. The
current `ppo_inference_bundle_v1` is write-once and supports both raw and
normalized PPO: it binds policy bytes, Observation v2, selected feature
indices/names and the optional fitted normalizer under one manifest digest.
`load_ppo_inference_bundle` requires that digest and the current feed's ordered
feature names. The fitted PPO strategy itself retains the selected feature names
derived from its training Dataset; publication rejects a caller-provided feed
whose selected names differ from that strategy-owned binding. The loader restores
that binding from the verified manifest, rejects selected-feature semantic drift before policy
deserialization, verifies policy bytes and SB3 spaces, and restores inference on
CPU. Historical `ppo_normalized_model_v1` bundles remain readable through
`load_normalized_ppo`; historical standalone research `model.zip` evidence is
not silently promoted to an inference-safe bundle.

Inference-bundle publication uses the shared atomic directory primitive. A
transient Windows permission failure is retried a bounded number of times only
while staging remains a regular directory and the target is absent. Exhaustion
or changed source/target state fails closed, and the publisher removes its own
staging directory; it does not publish a partial copy.

The no-refit replication verifier validates the stored slot-result schema
separately from the replay payload. Slot publication replaces the directional
evaluator's top-level `schema`, so fresh replay has no persisted schema peer; the
verifier excludes only that replay field before canonical payload comparison and
still requires every other field to match exactly. This repairs a verifier
comparison contract and does not by itself verify an existing execution artifact.

PPO environment/fitter callers can explicitly provide an immutable
`PreTradeRiskConfig` via `risk_config`. The same configuration applies when the
environment is created and after every reset, in both sequential and interleaved
layouts. Omission preserves the legacy execution-leverage-limited risk with
drawdown start/stop 1.0. This is a training-only opt-in; it does not alter policy
observations, rewards, action meanings, or replay risk. Research callers must
bind the explicit training configuration in their protocol and separately verify
that evaluation risk matches the intended deployment objective.
With the implicit default, PPOTradingEnv skips projection only when the proposal
is finite and within the execution-derived weight limit and drawdown is within
`[0, 1]`, where the default risk transform is an exact no-op. Explicit risk
configurations, invalid drawdown values, and proposals outside that limit
continue through `PreTradeRisk.constrain` so its validation and projection remain
in force.

Directional PPOのfitとdevelopment評価は `DIRECTIONAL_BASE_EXECUTION_COST` を共通authorityとして使う。zero overlayでもDataset由来のfee / spread / funding / borrowは消さず、特に `borrow_rate_multiplier=1.0` を学習・評価の両方で維持する。過去のPPO evidenceは生成時の旧implementation SHAにbindされたままであり、このcorrected execution contractのcontrolとして自動再利用しない。

`fit_ppo_strategy` の既定は従来どおり `sequential` であり、単一 `PPOTradingEnv` がfit symbolをfull-window episode単位でround-robinする。既存Studyやcandidateがlayoutを明示しない場合の意味は変えない。

fit symbolが複数あるsequential trainingでは、requested `total_timesteps` をSB3の`n_steps=2048` rollout単位へ切り上げた実効budgetが、各fit symbolへ最低1回のfull agent episodeを割り当てられることをfit前に要求する。episode長は`policy_stop_index - start_index`であり、terminal settlement用の内部barはagent transition数へ数えない。これは全symbolのnon-zero coverageを保証する下限であり、各symbolのsample数を完全に等しくする契約ではない。single-symbol fitとinterleaved layoutにはこのsequential coverage gateを適用しない。

Directional PPOはfinite-horizon endpointをdevelopment replayと揃えるため `settle_terminal_position=True` を明示する。agent decisionは `stop_index - order_latency_bars - 1` より前だけで行い、その後の予約区間では環境が `FLAT` proposalを同じ `PreTradeRisk` と `MarketExecutor` へ1 barずつ流す。forced settlementをagent actionとして偽装せず、settlement区間はagent transitionではなくepisode末尾のterminal economic costとして1つのterminal transitionへ畳み込む。このためsettlement内部へPPOのdiscount factorを別途適用せず、terminal rewardにはagent intervalのlog returnとsettlement各intervalの実現log wealth changeを加算する。capacity / turnover / venue admissionで完全flatにならない場合は残余を隠さない。その残余をfree markで報酬に計上せず、terminal rewardに `terminal_residual_exit_cost`（Gym学習報酬の残余exit cost）の負の対数収益 `log1p(-exit_cost / equity)` を加算する（wipe-outは執行器と同じ有限下限 `log1p(-1 + 1e-12)`）。infoは `terminal_settlement_complete`、`terminal_settlement_status`（`complete` / `unsettled_residual` / `unsettled_orders` / `economic_termination`）、`terminal_residual_exit_cost_amount`、`terminal_residual_log_return`、`terminal_residual` を返す。`terminal_settlement_log_return` は実行済みsettlement区間だけを表す。A2Cは同じ `PPOTradingEnv` を使うため同じ扱いになる。`settle_terminal_position=False` のgeneric PPOはsettlementを行わずepisode末尾の保有をmarkで評価する既定のままであり、この補正の対象外である。normalizerはagentが実際に観測するdecision rowsだけでfit/validateする。これはper-symbol training endpointの補正であり、developmentのshared-cash cross-symbol accountingまで同一になったとは主張しない。generic PPOの既定は `settle_terminal_position=False` のままである。

Directional PPO/A2C共通環境では、resetの開始から初期観測の正常返却まで、およびstepの最初の状態変更から観測・報酬・infoの正常返却までを未確定状態とする。執行・外部observer・予約settlement・残余exit cost評価・観測符号化の失敗や中断後は、成功したresetなしにstepを再試行できない。状態変更前の不正action・利用可能性検証は従来どおり拒否し、再試行を妨げない。失敗済みstepの会計・外部side effectをrollbackしたり、失われたtransitionを成功として補ったりする契約ではない。正常経路のreward・action・schemaは変更しない。

Age-aware Observation v3の保有期間比較は、generic PPO既定値をそのまま使わない。candidate-run、resolved-run、candidate-suite、candidate-result各境界は、v3なら `settle_terminal_position=True` と明示的な `PreTradeRiskConfig` を要求し、`drawdown_stop` が20%を超える設定を拒否する。学習と全symbol replayは同じrisk configを受け取る。これは注文前のstopであり、gapや執行損で実現drawdownが20%を超えない保証ではない。

`interleaved` は明示選択する学習layout capabilityである。fit symbolごとに同じ `PPOTradingEnv` を `symbol_indices=(その1銘柄,)` で固定して1個ずつ作り、in-process `DummyVecEnv` で同一policyへ束ねる。観測、reward、execution/accounting、hard risk、network、entropy係数、総 `total_timesteps` は変更しない。callerは `rollout_steps_per_env` を結果を見る前に明示し、`rollout_steps_per_env × env数` が既存PPO minibatch size 64で割り切れることを要求する。

Stable-Baselines3は全rollout単位で学習するため、requested `total_timesteps`と実際の`model.num_timesteps`は一致しない場合がある。`expected_ppo_realized_timesteps`がlayout別の丸め後step数を定義し、fit直後に実値を照合する。`lean_candidate_result_v3`はrequested/realized step数、layout、rollout長を記録し、load時にfit symbol数から再計算して検証する。新規のduration/risk Runは`lean_candidate_result_v6`を使い、保有期間、Observation schema、terminal settlement、全評価期間のカバレッジ、training suppression count、明示pre-trade risk configも記録・検証する。従来のv5 artifactは互換読込するが、全期間カバレッジ検証済みとは扱わない。layout比較では同じrequested値だけでは不十分であり、baselineとcandidateのrealized transition数も一致させる。

`A2CIntentStrategy` と `fit_a2c_strategy` は、PPOと同じprivate 3-action intent adapter、`PPOTradingEnv`、Observation v2、fit-scope専用 `PPOFeatureNormalizer` を再利用する。A2Cはsequential layoutだけを許し、各fit symbolに最低1 nominal full-window episode分のstep budgetを割り当てられるか、rollout `n_steps=5` 単位へ切り上げたeffective step数でfit前に検証する。このcoverageはbudget上の容量であり、risk termination等が起きる実行中に各symbolのtransitionを観測した証拠ではない。

requested step数 `T` は整数演算で `ceil(T / 5) × 5` へ丸める。fit metadataにはrequested/effective step数、rounding rule、seed、fit symbol scope、episode長、nominal coverage下限、および設定を記録する。A2Cは `MlpPolicy`、learning rate `0.0007`、gamma `0.99`、GAE lambda `1.0`、entropy coefficient `0.0`、value coefficient `0.5`、max gradient norm `0.5`、RMSprop epsilon `1e-5`、`normalize_advantage=False`、shared `[64, 64]` Tanh policy/value nets、CPU、seedを明示する。RMSpropはalpha `0.99`、weight decay/momentum `0`、centered `false` とし、policy/optimizer引数もfit metadataへ記録する。rollout単位の丸めによる追加は最大4 stepで、PPOと同じ計算予算や公平な比較を意味しない。これはsoftware capabilityであり、economic upliftは示さない。

`a2c_inference_bundle_v1` はPPO bundleとは分離したA2C専用schemaで、fit metadataを必須とする。manifest digest、Observation v2、選択featureのindex/name、normalizer、A2C policy bytesのSHA-256を結ぶ。load前にmanifest・feed feature schema・fit metadataを検証し、policy bytesはdigest確認済みのprivate copyからCPU上のSB3 `A2C.load` へ渡す。読み込んだpolicyのspacesを確認してからstrategyを返す。保存時にはPPO policyをA2C bundleとして扱うことも拒否する。この形式はsoftware上の安全な再利用契約であり、profitabilityやdeployment適格性の証拠ではない。

このlayoutは学習sampleの並び方を変える実装能力であり、性能改善・profitability・winnerを意味しない。developmentで比較する場合は、exact layoutとrollout stepsを別Controlled Factorとして結果前にpreregisterする。PPOの学習deviceはCPUへ固定し、同じsource/runtime identityがGPU有無だけで別のSB3 execution deviceを選ばないようにする。interleavedではSB3がsub-envへ異なるreset seedを配るため、execution RNGをfactorへ混ぜないよう`slippage_std > 0`の確率的slippageは現時点でfail closedにする。

PPOの**明示constructor / policy construction surface**はSB3 defaultへ暗黙委譲しない。current sourceはlearning rate `3e-4`、sequential `n_steps=2048`、minibatch `64`、`n_epochs=10`、`gamma=0.99`、`gae_lambda=0.95`、clip range `0.2`、value clipなし、advantage normalizationあり、entropy coefficient `0.0`、value coefficient `0.5`、gradient clip `0.5`、gSDE無効、`target_kl=None`を明示する。MlpPolicy側も既存のsmall `net_arch`に加えてTanh activation、orthogonal initialization、`FlattenExtractor`、shared feature extractor、Adam optimizer、Adam epsilon `1e-5`を明示する。interleavedでは`n_steps`だけresult-blindに指定された`rollout_steps_per_env`へ置換する。

これは**列挙したconstructor/policy defaultへの暗黙依存を除く契約**であり、Stable-Baselines3内部の完全な学習アルゴリズムをrepository sourceへ複製・freezeしたという意味ではない。rollout buffer、loss/advantage計算、optimizer実装その他のlibrary内部semanticsは、pinned Stable-Baselines3 / PyTorch versionとruntime provenanceが引き続きimplementation authorityの一部である。dependency versionやその内部semanticsが変わった場合は「同じPPO contract」と推定せず、新implementation identityとしてsource review・real integration・必要なresearch preregistrationをやり直す。これらの明示値は既存pinned runtimeで既に有効だった値の固定であり、economic resultを見たhyperparameter tuningではない。

## StrategyとRiskの責任分離

Executionの `max_leverage` から導く既定pre-trade riskは
`PreTradeRisk.default_for_execution` を単一のsemantic authorityとする。
PPO trainingとcanonical replayはprivateなdefault-risk factoryを持たず、この同じ
authorityを使う。これは閾値変更ではなく、training/replay間の将来driftを防ぐ
ownership契約である。

`PreTradeRiskConfig` の数値fieldは有限の組込み整数・浮動小数点のみを
受理し、真偽値や派生数値型の変換・比較hookを呼び出す前に拒否する。
`emergency_turnover_override` は組込みの `bool` のみを受理し、型偽装hookを呼ばない。
`max_turnover=None` は従来通りで、正常な数値fieldの
型・閾値・計算順序を変更しない。外部callerは数値を明示的に正規化する。

Risk / executionが担当するもの:

- maximum gross exposure
- maximum absolute weight
- leverage / margin / insolvency
- drawdown emergency
- liquidity / participation capacity
- minimum notional
- tick / lot constraints
- inactive / untradable state
- malformed/invalid stateのfail closed

同じentry/exit判断をstrategyとriskへ二重実装しない。

strategyのlogical intentから作る `desired_quantity` はrisk適用前のproposal stateである。静的なhard cap（drawdown縮小を伴わないmax gross / max absolute weight等）は、transient projectionが同時発火していない場合だけbounded targetへ再束縛できる。`max_turnover` が理由に含まれるtargetはhard capや `hard_risk_turnover_override` が併記されても収束途中のstepであり、次barの `desired_quantity` へ書き戻さない。これにより、価格drift後のLONG→SHORT反転でも最初のdeleveraging targetへproposalが凍結せず、元のSHORT proposalから毎barturnover stepを再計算する。`drawdown_deleveraging` もその時点のdrawdownから毎bar再計算するtransient projectionであり、制約後quantityを次barの `desired_quantity` へ書き戻さない。同じdrawdown・同じ価格・同じintentならdrawdown scaleはidempotentに同じtargetを返し、50%→25%→12.5%のように同じscaleを自己再適用しない。single-symbol replay、shared-cash replay、PPO training envはこのproposal/risk state分離を共有する。

## Execution / accounting authority

従来のnative replayにおけるP&Lの正本は `MarketExecutor + BookState` の一経路である。商品別の明示イベント会計については後述する。

### Opt-in strict cross initial margin (M1)

`ExecutionCostConfig(margin_mode="cross_strict", max_leverage=..., maintenance_margin_rate=...)` explicitly selects the new signed-notional, single-collateral simulation contract. It keeps the existing serialized execution-policy fields/schema and binds the new mode in all policy identities; ordinary `cross` and `isolated` retain their previous behavior and digests. `simulation/margin.py` owns the strict initial/maintenance valuation. It admits finite native leverage in (0, 10], maintenance no greater than 1/leverage and a positive collateral haircut at least as large as maintenance. Position gross is the sum of absolute marked notionals, not net exposure. Collateral equity is signed cash plus short liabilities plus haircut-adjusted long value, bounded above by the canonical represented book equity. Initial requirement is gross/leverage and maintenance requirement is gross times the declared rate. Comparisons use exact rationals of the admitted binary64 amounts; nonrepresentable diagnostics fail closed. Available initial margin and initial deficit are distinct nonnegative quantities. Positive gross with collateral at or below maintenance triggers the existing conservative costed flatten; the OHLC adverse box uses long lows/short highs. The existing insolvency valuation choice, including explicit retain_debt, remains separate.

At order admission the sequential processing-open projection checks initial/maintenance headroom with the same margin authority, without assuming unexecuted closing proceeds. This is not a persistent exchange open-order reservation or a forecast of future fees. At actual fill, BookState evaluates the exact accepted quantity, actual fill/valuation marks, actual fee/spread/impact and proposed cash before changing any book field. An unaffordable expansion or reversal produces no_fill/insufficient_initial_margin, consumes no capacity and debits no fee. A genuine same-direction position reduction can still execute when initially over cap (ordinary order and reduce-only admission rules still apply); maintenance/insolvency may force settlement. There is no automatic shrink-to-affordable sizing. The public read-only MarketExecutor.margin_snapshot exposes position-only margin diagnostics; this is not a venue account balance. Spot cash and strict cross are mutually exclusive.

Only explicit cross_strict opts the default risk factory into the declared leverage instead of the historical min(1, leverage); explicit risk configuration remains authoritative and must fit the executor. Numeric shared portfolio replay and joint PPO use the same signed quantities, risk, margin, fees and exact HOLD/terminal settlement paths. Legacy directional strategy gross_budget contracts remain capped at one; no existing research protocol or checkpoint is implicitly promoted. Explicit native fixed/calendar-month/session linear carry can use cross_strict, keeping the same complete-grid, contract-unit, event-price, deterministic MARKET, previous-bar capacity, zero additional latency and no partial-fill carry gates. Sparse clocked linear replay admits cross_strict only without pending continuation. Strict Spot and older unlevered carry keep their original limits.

The optional `simulation.margin.FixedMarginSchedule` extends the same strict authority with progressive quote-notional brackets for each symbol and side. `MarketExecutor`, `SharedPortfolioSession`, `run_shared_cash_replay` and `run_shared_portfolio_replay` accept `margin_schedule` only with explicit `cross_strict`. The immutable tuple binds Dataset ID, ordered symbols, declared single quote/collateral currency, source SHA-256 and UTC nanosecond known/effective/exclusive-end timestamps covering the Dataset decision window. Missing, stale, future-known, duplicate or reordered rules fail closed; declared metadata is not authenticated exchange evidence. Increasing cumulative upper bounds end in an unbounded tier to value existing exposure after price jumps. Requirements sum marginal-band widths times exact binary64 rates; rates are nondecreasing, maintenance <= initial, initial slope >= 1/max_leverage and maintenance slope <= haircut. The adverse long-low/short-high check therefore remains valid across tiers. The scalar book maintenance rate is a diagnostic, not a second margin authority. A versioned `tiered_cross_margin_execution_v1` runtime identity binds the schedule digest; omission preserves legacy cost payloads/digests. Native admission, actual fill, marked maintenance and shared replay ledger use the same schedule and existing full-flatten behavior.

The opt-in Gym, joint PPO training, frozen bundle inference and paired replay also accept the same fixed schedule, with or without a dynamic exposure grid. Gym requires an identity-verified Dataset, matching objective currency, complete Dataset time coverage, strict cross margin and compatible risk limits. The canonical schedule payload preserves the original digest preimage; restoration verifies native field types, closed rosters, digest and canonical bytes, bounded to 1024 symbols and 1024 brackets per side. Gym prevalidates the persisted representation before reset. Its initial schedule, Dataset, financial window, capital, cost, risk and action bindings cannot drift during a run. The versioned tiered training declaration and journal contain the full schedule and digest, and the fitted transform execution-context digest binds it. The loader refuses absent or changed schedules before checkpoint deserialization; the paired published-data replay forwards the same validated schedule into the actual native session, including session elapsed replay. Absent schedules retain prior schemas and digest semantics. This does not switch the underlying BookState to the explicit product-specific futures/credit wallet.

The existing native executor remains a signed-notional simulation, not a venue-specific futures wallet. The separate product account API below owns explicit derivative wallet, credit liability and persistent reservation semantics. The separate opt-in product event, replay and learning paths below do not replace the native executor. Credit, standard Hyperliquid cross/isolated partitions and generic owned multi-asset collateral each have their own pinned local event/replay/PPO contracts, including the supported joint owned-collateral allocation actor. These do not imply arbitrary composition of product, tier, collateral and clock modes: the native fixed/month/session signed-notional executor retains its own narrower carry and pending-order gates, and the generic owned-collateral event path remains single-settlement-currency and excludes tiered/Hyperliquid-partition rules. Source-pinned Hyperliquid metadata and documented Binance interest/credit examples test their declared rule subsets, not complete venue execution, historical availability or wider conformance. Hedge mode, multiple settlement currencies/FX, expiry/delivery, inverse and option products require separate justified contracts rather than implicit admission. No live order, economic evaluation or research permission is implied.


執行費用による資産枯渇は、正の実費用が執行直前の評価資産額以上の場合に判定する。固定の通貨単位epsilonを差し引いて、まだ正の残存資産がある口座や真のゼロ費用を費用枯渇扱いしない。執行後の実際の非正資産に対する既存のinsolvency判定は維持する。

### Explicit product account transitions (M1)

The opt-in `simulation/product_accounts/` package separates linear futures from cash credit rather than reinterpreting signed-notional BookState cash. Each account is an immutable state with bounded exact rational monetary values, explicit observed event inputs, canonical payload and digest-checked restore. LinearContract declares multiplier, independent long/short leverage in (0, 10] and a maintenance rate bounded by both initial requirements and one. FuturesAccount tracks one net quantity and average entry per contract, realizes closing P&L on reduction/reversal, and derives wallet = initial collateral + realized P&L + funding - fees. Marked unrealized P&L is separate; short opening does not credit sale proceeds. Negative equity/wallet is retained. CreditAccount instead tracks free balances, borrowed principal and accrued interest per asset in a single quote valuation; an explicit borrow increases inventory and liability together. Trades cannot create implicit borrow; explicit repayment clears interest before principal. Accrual uses simple principal-only interest with explicitly supplied year fraction and rates, not inferred venue compounding or rounding.

The opt-in `CreditMarginAccount` wraps the unchanged CreditAccount ledger with a static `CreditLimitPolicy`: a source digest, exact ordered quote-first asset roster, per-asset total-debt limits in native units (principal plus interest), and a maximum total quote-valued liability / marked equity ratio. A voluntary borrow or actual fill is admitted only against the complete post-transition marked account, including actual execution price and fees. `trade(..., auto_borrow=True)` explicitly borrows just the missing base or quote units, including a quote fee shortfall; no pending fill proceeds are assumed. With `auto_repay=True`, repay only newly received base or net quote proceeds, interest first, up to outstanding debt. Both switches default off. The entire candidate is immutable and a rejected fill exposes no intermediate loan, fee, or trade. Debt is not netted against free holdings when checking limits. Price changes and interest accrual can create a breach and must not erase liabilities. While breached, new loans are prohibited; a non-financed trade must cure the breach or strictly improve at least one limit deficit without worsening another. Explicit repayment from existing funds remains possible. The state and policy have separate versioned payloads and digest-bound restoration, including an externally supplied expected policy digest; a breached observed state can be restored without being readmitted as a new opening account. These are the default static local admission rules, not authenticated venue limits.

The explicit CreditLimitPolicy(dynamic_borrowing=True) mode adds `product_accounts/credit_borrowing.py` and a mandatory current CreditBorrowingObservation: native quote-first asset roster, observed index, non-null source digest, exact gross principal-plus-interest debt caps in each asset's units, and per-base buy/sell new-financing permissions. A buy uses the shared quote loan pool; a sell uses its base pool (any quote shortfall is also gated by that direction). These flags govern new loans, not permission to trade owned inventory or repay debt. Effective native new-loan headroom is max(0, min(static cap, observed cap) minus actual outstanding debt). The existing aggregate static debt/equity admission and maintenance authority remain independent; a falling observed lending cap stops new borrowing from that pool but does not write off debt, make the static account breached or itself authorize liquidation. Existing cash-funded trades and repayments may continue subject to static admission. Dynamic direct unscoped borrowing is forbidden; actual attributed trade financing checks both the current direction and pre-fill headroom before any loan, without counting a same-fill anticipated repayment. No per-position quote allocation, venue-wide utilization model, guaranteed fill or live lending authority is implied. The dynamic policy/margin/order-account identities and observed lending snapshot are versioned and checked on restore; static payloads remain byte-identical. Order lifecycle and explicit maintenance liquidation are separate opt-in wrappers below. Existing CreditAccount transitions and payload identity remain unchanged.

The opt-in `CreditOrderAccount` in `product_accounts/credit_reservation.py` reuses CreditMarginAccount and the native OrderIntent/PendingOrder/OrderBookState. It binds a Dataset and static credit policy to one active MARKET order per base asset, GTC or IOC, eligible strictly after submission. Buy reservations aggregate worst-case quote debits at the declared upper price and fee ceilings; sell reservations aggregate base-unit debits at the declared lower price and fee ceiling (at most the sale proceeds). Cash-only commitments require existing units; the remaining aggregate shortfall consumes prospective borrowing capacity, not actual loans. Aggregate gross debt (including interest), asset caps, marked equity less all worst-case execution losses, and total liability/equity cap are checked without taking credit for unfilled sale proceeds, purchases, expected gains or repayments. Dynamic mode also treats a finance-disabled direction as a cash-only commitment, checks aggregate prospective borrowing against current effective per-asset headroom, and rechecks all actual shortfalls at the fill mark. A GTC commitment that no longer fits in the current constraints remains pending without a fill if its residual commitments cannot be admitted; IOC searches the largest admissible fill and expires the remainder. Reserves can revalue into a deficit after marks, observed borrowing-cap changes or explicit interest; keep real balances and pending commitments, refuse new admissions and recheck all remaining commitments after an actual fill or voluntary loan/repayment. No separate escrow balance or monetary ledger exists. Actual exact decimal partial fills change only the underlying ledger with explicit automatic financing/repayment flags; enforce side price and fee bounds, causal eligible index, one realized fill per order per index, and exact remaining quantity without native completion rounding. IOC residuals expire and GTC residuals remain reserved. Interest is supplied by caller once per asset/mark; no implied elapsed time or future interest. The capacity helper enumerates up to 1024 whole-lot candidates in descending order and chooses the largest admitted actual fill; because repayment and remaining commitments can be nonmonotone, it does not assume binary-search feasibility. Above the explicit search bound or on structural/arithmetic errors fail closed, not approximate. Skip only typed CreditAdmissionError economic refusals; no-capacity/unaffordable IOC expires with zero cost, GTC remains pending. Canonical snapshots and replay-verifiable capacity receipts bind the full policy and prior state. Optional native CreditFillLimits adds exact decision-bound gross and per-symbol ceilings: each non-reducing candidate in the existing descending lot search must satisfy both using all signed net base inventories at actual observed marks divided by positive post-fill equity, including execution loss, interest and fees. Debt admission still uses gross liabilities; exposure limits do not net liabilities for credit purposes. A strictly smaller same-side net quantity (or flatten) is permitted despite a remaining exposure breach, subject to existing credit admission; reversal is not exempt. Rejected candidates commit no loan, fill, fee or capacity consumption. A zero-fill unaffordable outcome includes risk refusals. The event and capacity receipt schemas separately identify supplied limits and replay requires those same external limits. No-limits receipt and account payload identities remain unchanged. Maintenance/liquidation is not blocked by ordinary exposure limits. This is a conservative local model, not an order router or a guaranteed loan facility.

`product_accounts/credit_liquidation.py` defines a separately caller-pinned maintenance equity/debt rule, Dataset/reservation policy, asset, index validity, exact lot and distinct execution/liquidation fee rates. Maintenance must be strictly below the positive initial equity/debt boundary; equality with the maintenance threshold is a breach when debt remains. Initial-only deficits do not authorize forced liquidation. At the observed index cancel all pending orders, repay existing same-asset funds against debt in quote-first roster order (interest first), then if still breached attempt one caller-selected adverse-or-at-mark buy-to-cover or collateral-sale leg within supplied capacity and existing funds/owned inventory. No new borrowing, negative free balance, phantom fill or debt write-off. Repay actual received units or net sale proceeds; when quote debt is absent, collateral-sale cash can fund a later explicit cover. Equity is affine in filled lots and debt relief is concave (sale repayment saturates); use bounded exact logarithmic peak/prefix search to choose the first restoring lot, including an interior cure when the largest fill would not restore. Otherwise fill available whole-lot capacity, retaining residual inventory and liability. Separate fees are charged once through CreditAccount.trade. Record actual cancellations, same-asset repayments, signed quantity, fees, received-unit repayment, status and exact after-state digest; replay verifies against prior state and pinned rule. Zero capacity records an attempt without invented trade. A persisted one-attempt-per-mark marker prevents repeated liquidation/new order/new borrowing at the same mark, and requires interest before liquidation. No automatic venue priority, best asset selection, debt forgiveness, live authority or legacy MarketExecutor routing is implied; forced liquidation never borrows.

The separate opt-in `product_accounts/credit_event.py` orchestrates the credit lifecycle on an exact observed clock without owning another ledger. Its pinned CreditEventPolicy contains the complete ordered base-asset liquidation rules with one common maintenance threshold, native decimal lot sizes, consistent Dataset/reservation policy and validity intervals. CreditEventState binds the prior CreditOrderAccount, UTC ns clock anchor and observed quote-first annual rate roster for the next interval. Each externally pinned canonical event must advance the mark index by exactly one and UTC time strictly, contain the complete ordered market roster, explicit adverse-or-at-mark buy/sell prices, ordinary fee rates and shared per-asset executable capacity, complete next borrowing rates and declared availability no later than its timestamp. The first state and its rate observations are caller-supplied anchors, not authenticated history. No fixed cadence or future rate is inferred. Mark/expire orders, accrue simple ACT/365F interest from the previous rates and elapsed principal (before actual new fills), then check maintenance. In dynamic mode each market event must supply a new index-matching observation, installed at its mark before interest/fill admission, never reused or inferred from a later row; static and dynamic tapes cannot mix. If healthy, process eligible prior orders once in asset roster order with the existing bounded affordable-lot helper; recheck maintenance before the next fill and after the last. If breached, preempt remaining voluntary fills and attempt one automatic liquidation leg. Selection uses post-sweep net units solely for ranking: largest marked net base debt that can be covered by at least one lot within cash/remaining capacity first, otherwise largest marked net owned collateral with at least one executable lot, stable roster order for ties. If neither exists, the existing liquidation transition still cancels and sweeps without an invented fill. No global optimum or venue priority is claimed. Ordinary fills and liquidation share remaining per-asset capacity. The canonical immutable result records elapsed fraction, exact interest units, expired IDs, nested fill/liquidation receipts, remaining capacity, marked equity delta and final state digest. Restore requires the same policy and checks pending original and residual lot alignment. Replay recomputes the entire event from pinned inputs; structural failure aborts without partial state, not an economic refusal. The 1024 ordinary-lot search limit still applies. Existing standalone account APIs retain their no-limits defaults. Formal economic evaluation remains separate work.

The opt-in `product_accounts/credit_tape.py` binds a bounded native sequence (3–100000 events), complete ordered base-asset roster, one Dataset and event policy digest, strictly increasing UTC ns and consecutive absolute row indices. Its flat-account constructor verifies the caller-pinned tape and policy, full rule validity and the exact static credit limit/reservation policy, starts with actual quote cash and zero debt/inventory, and takes next-interval rates (and the current dynamic borrowing observation when explicitly enabled) from the first observation. No pre-episode interest is invented.

`evaluation/credit_dataset.py` admits independently digest-pinned published Dataset bytes and a canonical credit tape. A producer supplies `credit_tape_provenance(tape, policy)` in the Dataset identity before assigning the final Dataset ID: commit every event field except the recursive Dataset and event policy digests and the complete policy preimage except embedded Dataset IDs in the rules. After assigning the final ID, both rules and events must bind it and the recomputed policy digest. This covers exact execution quotes, capacities, source hashes, base and quote borrowing rates, liquidation rules and the static reservation/limit policy digest. The loader checks complete index/time/availability/asset roster, continuous clock, base units and unit multipliers, active/tradable/bidirectional masks, static all-true borrow masks or dynamic exact base sell-side financing permission masks, and exact binary64 projections of mark, taker fee, native lot and observed annual base borrowing rate. It refuses unsupported futures funding, dividends, splits, cash yield, inconsistent borrow masks, venue tick/minimum-notional/participation restrictions, maker/spread overlays and inconsistent legacy fees. Quote borrowing is a distinct explicit tape rate, not Dataset cash yield. Exact dynamic caps and buy-side borrowing permissions come from the independently pinned event preimage, not the Dataset boolean mask or OHLC/volume. OHLC and volume do not create or authorize executable prices/capacity. This is content correspondence, not historical source authentication. The published target-session factory verifies both artifacts before constructing a fresh session and includes the exact artifact digest in its context; the lower-level constructor's optional digest is only a declaration.

`stateful/credit_session.py` provides a distinct exact-unit target session and an explicitly opted-in weight-target mode. A caller specifies an immutable ordered vector of signed lot-aligned Fraction net base quantities or None/HOLD, explicit initial cash, borrow permission, reservation price buffer/fee ceiling, terminal reserve and a per-order lot bound at most 1024. Size the delta from the current net free-minus-debt inventory, round the delta toward zero in native lots, and cap it to that order bound; do not consult future rates, quotes or capacity. Submit only next-event IOC orders in roster order using current marks, with actual financing/repayment owned by the existing credit admission and event APIs. Record typed economic refusals, never suppress structural failures. A liquidation attempt or nonpositive equity prevents new decisions at that observed mark. Actor decisions stop before the reserved terminal events; nonpositive equity enters settlement and advances the remaining observed window. Terminal settlement disables new borrowing, repays available same-asset funds interest-first, attempts genuine lot-sized inventory reduction at next events and sweeps actual available repayments afterward. Initial-only credit deficits can conservatively block reservations; partial capacity, lot dust or remaining debt can make settlement incomplete. No debt write-off, fractional fabricated fill or early successful termination. A valid endpoint requires quote cash only, no other inventory/debt and no outstanding orders at the requested end. The exact reward is marked equity delta divided by initial quote capital, including all settlement events; result receipts bind target, pre/post sweeps, requested lot deltas, order decisions, full event receipts and final state. Session context binds config, both policies, tape and optional admitted publication identity and refuses drift before another transition. Compute the whole step before committing in-memory state. The original unit mode has no weight-risk guard; its configuration, intent and receipt identities remain unchanged.

Opt in with a native PreTradeRiskConfig on CreditTargetSessionConfig. The separate `stateful/credit_risk.py` computes signed marked net base value / positive current equity, projects the requested finite signed weights (within [-10,10]) through the existing PreTradeRisk, then rounds approved target inventories toward zero in native lots. None preserves exact inventory unless hard risk changes the target; do not round-trip an unchanged HOLD through float or lot sizing. Peak equity and maximum observed endpoint drawdown are maintained exactly after each event, including settlement; drawdown is capped at one for risk. The actor weight entry is exclusive: raw unit actions are refused in weight mode, and weight actions are refused in legacy mode. Decision-scaled gross and per-symbol ceilings are bound to the weight-mode intent and every ordinary fill receipt; terminal actions use zero ceilings and the existing no-new-borrow settlement. Only current observed prices, risk state and marks determine targets, never next-event capacity, prices or rates. Weight-mode context/step schemas bind configuration, requested/current/approved weights, effective holds, risk reasons, exact limits, target units, post-step peak and drawdown. Turnover is a decision projection, not a second exact actual-fill turnover cap. Price/interest drift, fees, lot dust, insufficient capacity and partial reductions can leave actual exposure beyond a limit; no guarantee of continuous exposure compliance or forced success. No new ledger, venue conformance or economic research authority is implied; the native credit admission owns the optional dynamic lending checks.

The opt-in `strategies/rl/credit_env.py` adapts this same weight session to Gymnasium. Require explicit risk config and an ordered ExposureActionGrid within the configured per-symbol ceiling; each MultiDiscrete code maps to the corresponding signed target, with zero code reserved for exact HOLD and a separate explicit flat action. Observation schema local_credit_gym_observation_v1 is a fixed ordered float32 vector: per-base free/principal/interest units, net value per initial capital, current mark, observed execution quotes/capacity/fee, next annual borrowing rate, lot, remaining static debt cap and liquidation fees; quote free/principal/interest and remaining cap per capital, quote next rate, exact-ledger equity and liability per capital, observed aggregate debt headroom, policy ratios, breach/liquidation flags, fees, endpoint peak/drawdown, observed elapsed seconds and remaining actor events. Headroom is an observed ceiling, not a promise of borrowing or a second admission rule. No next event, future rate or unobserved feature is exposed. Nonrepresentable float32 values including nonzero underflow are refused; no silent clipping. UnrepresentableCreditObservation retains the exact committed CreditTargetStep when projection fails after a step; on reset it has no committed result. The episode still requires reset, and the failure is never an admitted training endpoint. Context pins tape, both policies, risk config, grid, field order, session digest and optional published Dataset artifact; reset/step refuse context and space drift. Every step delegates to step_weights exactly once, returns its fixed-capital reward and receipt, and poisons the episode after a committed transition if observation or terminal validation fails. Incomplete cash settlement raises IncompleteCreditSettlement with the retained exact result rather than claiming a successful learning endpoint. Fresh reset has a flat independent ledger. The separate dynamic raw/feature observation schemas append symbol-major observed base debt ceiling/effective headroom and buy/sell financing flags, then observed quote ceiling/effective headroom per initial capital, before optional fitted features. The existing static headroom fields retain their meaning. Current observations only; mode and field roster are pinned in Gym context and training/evaluation semantics. Existing static observation/context identities remain unchanged. Dynamic published fit and deterministic Bundle replay use the same Gym and exact ledger, with actual synthetic PPO required without skip.

`strategies/rl/credit_replay.py` runs a fresh credit Gym with a caller-supplied actor, bounded to 100000 steps and 64 MiB canonical step/terminal receipt bytes. The exact reward sum, full requested window, terminal state, residual debt and receipt digests are reconciled. An incomplete endpoint can be retained as noncomparable evidence (or raised when settlement is required). It does not deserialize a model or verify model provenance. The published Gym factory in evaluation/credit_dataset.py uses the existing independent Dataset/tape admission before building the environment; the raw constructor's optional artifact digest is declarative only. The PPO Runtime CI lane requires the actual synthetic SB3 learning/checkpoint smoke to pass without a skip, including optimizer parameter advancement and deterministic before/after checkpoint actor receipt parity. No economic performance or research authorization is claimed.

The opt-in `strategies/rl/credit_bundle.py` publishes a separate credit PPO bundle with native explicit SharedPortfolioPPOConfig, one fresh CPU MlpPolicy (two 64-unit Tanh layers per actor/value network), gamma=1 and bounded steps/optimizer sample use. `credit_training_journal.py` records the actual ordered actor steps including pre/post float32 observation digests and exact financial receipts; a committed failure poisons the private training wrapper. The existing product-neutral computations in hyperliquid_optimizer_recorder/lineage are reused unchanged (including their historical internal schema name), joining actual SB3 rollout buffer samples, GAE, minibatches and observed optimizer updates to independently replayed credit actor facts. They do not independently reproduce the numerical gradients. Require at least one complete cash-settled episode, exact declared actor count and at least one optimizer update; an active final prefix is allowed, not counted as a completed episode. Failed training does not publish a completed bundle.

`credit_bundle_contract.py` binds the closed manifest roster, SHA-256 and sizes of journal/lineage/checkpoint, original training context, observation/action spaces, exact training config, final model/optimizer state digests and scoped Python source/runtime identities. Use bounded canonical metadata and journal rows, verified regular-file reads and atomic no-replace directory publication; a stable trusted output parent and trusted external manifest digest are prerequisites. For restoration, independently pin the evaluation environment, require its first timestamp strictly later than the last training timestamp (including reserved settlement), and compare execution/observation semantics with only Dataset-specific identities and already-validated rule index windows removed. Retain rule source digest, all static credit/maintenance terms, risk/grid/capital and raw-vs-published mode. This is a content/time contract, not historical source authentication or proof of untouched data. Read-only admission verifies all evidence and the checkpoint bytes without model deserialization. The loader verifies the same evidence, passes only a digest-verified private copy to SB3, checks model architecture/config and checkpoint binding to manifest (excluding checkpoint bytes), and checks policy/optimizer state against lineage. Check pinned source/runtime and environment identity again before publication, after evidence verification, at the verified private-copy/deserialization boundary, after checkpoint validation and read-only admission. Refuse a short manifest write rather than publishing a truncated artifact. Frozen replay additionally binds the manifest source/runtime digest and refuses source/runtime or model/optimizer state drift before and after replay, with the unbound actor replay schema unchanged. These checks compare selected source bytes and declared runtime, not a complete in-memory process attestation. This is not a sandbox for untrusted pickle or hostile callers. PPO Runtime requires actual credit bundle training/restore/later replay without skip. Independent numerical gradient reproduction and M2 research/final authorization remain separate.

The optional `strategies/rl/credit_features.py` fits local features with the existing PPOFeatureNormalizer (equal symbol weighting) and global means/standard deviations from available values on the original actor window only, first tape index inclusive to last index minus terminal reserve exclusive. Every local symbol/feature and declared global feature needs at least one usable training value; constant scale falls back to one. Require native identity-verified Dataset, exact roster, observed UTC/availability correspondence and explicit weight config. Retrospective xa_ globals are refused. Bind training Dataset artifact/tape, terminal timestamp, ordered feature names, feature config and exact statistics/counts in the transform. CreditFeatureView exposes only the current actor row, concatenating local standardized/mask/staleness and global standardized/mask/staleness-hours; unavailable values are zeroed, terminal feature vector is zero, and nonfinite/nonzero-underflow float32 projection fails closed. It admits a separate strictly later Dataset only with the same feature schema/config and the original frozen transform. Gym feature mode uses a separate context/observation/semantic schema, pins the view, and preserves raw-mode context/observation bytes. Bundle fit and load recompute the original actor fit before training/deserialization; evaluation never fits statistics. The raw-mode bundle source/runtime contract intentionally changes when source owners change; prior exact-source bundles are not silently migrated. A fitted view does not authenticate upstream feature construction or source causality.

`evaluation/runs/credit_published.py` composes the existing independently pinned published Dataset/credit tape admission and native credit Gym/Bundle/actor replay. A native PublishedCreditInputs retains distinct Dataset artifact, tape and rule identity; fit_published_credit_ppo constructs only an admitted environment, in raw or fitted mode. A CreditComparisonPlan pins both independently verified input pairs, shared static credit limits and session/grid, exact training config, feature mode, bundle, research context and existing Candidate Run implementation/runtime provenance; require distinct Dataset IDs/artifacts and a strictly later evaluation start after training settlement. Recompute the original transform only when fitted mode is declared, use the same frozen transform and evaluation environment for cash and PPO, and replay both without refitting the model. Cash must remain initial quote with zero exact reward. A noncomparable candidate retains complete native receipts and residual debt/inventory with a null comparison delta. Publication uses a bounded canonical result and atomic no-replace directory rename, with disjoint output and source roots under caller-managed stable paths. Read-only verification requires external plan/result digests, replays both arms and compares canonical bytes rather than trusting stored actions or summary. CI requires actual raw and fitted published comparison tests without skips, retaining existing credit Gym/Bundle and PostgreSQL gates. No economic profitability, unused/final-data or live authorization is implied.

`evaluation/experiments/credit_study.py` admits a registered 2–32 seed cohort over the same published credit comparison, with unique ascending PPO seeds and distinct bundle digests. All training controls except the PPO seed, Dataset/tape/rule contexts, exposure grid, static limits, feature mode, risk and initial capital are fixed; the reset seed must differ from every PPO seed. Bind the shared StudyResearchContext, Candidate Run provenance and explicit bootstrap seed/count/block length in the development-only plan. Prepare verifies all bundle bytes and training evidence without deserializing a model or running evaluation; no fit occurs in Study. Reuse StudyStore, descriptor-pinned directory paths, mutation/publication locks and write-once JSON. Disjoint Study/Dataset/bundle roots required. One durable started marker precedes the candidate replay; subsequent failure retains existing per-seed results and a failure marker, never permits a retry at that root. Verification holds a read-only publication gate, requires exact member roster and external plan/summary pins, regenerates every registered comparison and compares all seed/result/summary canonical bytes. No incomplete or failed seed can disappear from a successful summary.

`credit_study_samples.py` joins all native actor and terminal event deltas to the declared initial quote capital, validating bounded canonical receipts, session and event order/ACT365F clock, state chain, exact decoded terminal ledger, settled status and sum of exact event/actor/equity increments. This is a numeric projection of independently replay-verified comparisons, not a separate execution verifier. Repayment of matched free assets is equity-neutral; principal changes, interest, fees and liquidation remain in event deltas. Require a full event window even for an incomplete credit settlement and identical zero-reward cash baseline across seeds. Retain the exact per-seed totals, terminal digest and settlement status; if any is invalid, cohort median/worst/bootstrap are null. Otherwise compute exact median total, worst seed (ascending tie break), and per-event median across seeds, then the mean of those event medians. Use the existing moving-block bootstrap only for a regular event clock with at least two full blocks; cap total seed-event rows at 1,000,000, bootstrap draws at 10,000 and event-draw work at 10,000,000. Bootstrap is descriptive, not independent across seeds or an economic significance/selection claim. Actual synthetic multi-seed fit/preparation/run/reverification is required without skip in PPO Runtime. Final authorization remains separate.

`evaluation/experiments/credit_experiment_contract.py` defines the separate credit controlled development research plan and registered trial identity. The only allowed factors are the fitted feature mode, total PPO training timesteps, and rollout/minibatch layout (n_steps/batch_size). The factor must change at least one permitted field and no other field. All Dataset/tape/credit rule/risk/initial-capital, seed and research-context/bootstrap/runtime declarations and other training controls remain fixed. Exclude bundle digests from the controlled configuration identity but require distinct bundle identities across the entire history; repeated configurations are refused. Compare the exact paired seed reward increments, using only replay-verified full-window settled outcomes. Accept only when all candidate terminal equities are positive, the median paired gain is strictly above the registered nonnegative threshold, and the candidate median total reward strictly improves on the incumbent. Otherwise keep the incumbent or mark an incomplete endpoint inconclusive. This is a development policy, not a statistical or economic significance claim.

`credit_experiment.py` owns the bounded sequential registry (1–16 trials), reusing the credit Study admission/replay and StudyStore descriptor-pinned write-once publication, with disjoint registry/child/source paths and lock identities. An externally pinned verified baseline and empty history precede registration. Register exactly one prepared, not-started child before evaluation, hold its read gate through definition publication, recheck prepared plan/roster/lock after bundle admission, and bind the incumbent and previous history. All mutations require external plan/history pins, closed member roster, sequential definition/outcome chain and metadata readback before publication; no fresh model fit or execution in the registry itself. Consume only a replay-verified child summary with external digest; interrupted child outcomes bind committed seed-prefix hashes and optional failure marker without scoring partial results. A failed or inconclusive trial consumes its budget and cannot later be silently discarded. The terminal development freeze requires at least one completed trial and no pending trial; any incomplete/failed baseline or trial prevents candidate selection even after subsequent gains. Freeze is write-once with a distinct schema, carries the exact history and selected evidence if eligible, and always sets final_evaluation_authorized false. Verification holds the read gate, checks the supplied freeze/history pins and regenerates all child decisions/failure snapshots; no final-test credential can be derived. Caller-managed stable trusted roots and pins remain prerequisites. The actual synthetic two-cohort registered fit/run/decision/freeze and interrupted prefix tests must execute without skips in PPO Runtime.

FuturesMarginAccount binds its contract roster and reservation policy to native OrderIntent identities and reuses OrderBookState/PendingOrder. At most one active MARKET order per symbol is supported, GTC or IOC, eligible after submission. Initial margin uses the shared exact margin arithmetic with the corresponding side leverage. Outstanding non-reduce-only orders reserve the full remaining notional at max(current observed mark, declared price ceiling) and all outstanding orders reserve fees at their declared ceiling rate. Unfilled close orders never release position margin. Revaluation changes the reservation without inventing fills. Partial fills consume exact remaining quantity, explicit fees and margin; cancellation/expiry releases only remaining reservation. Reduce-only orders cannot reverse and are allowed to settle an already reserved reduction during a deficit. Expansion is refused during maintenance breach and on insufficient post-fill headroom. IOC remainders expire; a fill exceeding exact residual, effective price/fee bound, or event time is refused without changing state. An already booked funding event cannot be booked twice at the same mark, and close-assigned funding starts a barrier to further fills across the entire roster. Restore validates native order identities, exact state and reservation correspondence. A digest is a content check, not authentication or a complete replay proof.

The optional fixed progressive schedule is also supported by FuturesMarginAccount, using the same exact marginal-band arithmetic as the native cross-margin engine. This separate versioned product account/policy binds the schedule payload/digest, Dataset identity, ordered contracts, quote currency and an explicitly observed UTC nanosecond mark time within validity. Initial/maintenance slopes cannot undercut the linear contract's side leverage or maintenance floors. Mark index and timestamp must advance; the caller still owns their correspondence to actual Dataset events. Position margin uses the signed marked notional. For same-side non-reduce-only pending orders the reserve is the incremental initial requirement above existing inventory valued at max(mark, declared ceiling), not an independent fresh first band. Opposite-side orders reserve their full order notional without credit for an unfilled close; reduce-only orders still reserve fees. The remaining reservation is revalued after partial fills, marks and cancellation. Legacy absent-schedule account/policy digests and payloads are unchanged; a tiered checkpoint cannot rebind a pending order to a different schedule.

`product_accounts/liquidation.py` adds an explicit forced-reduction event for the uniform-rate or fixed-progressive linear futures account. A native immutable LiquidationRule binds the dataset, contract, quote unit, source digest, observed-index validity window, whole-contract lot size and distinct execution/liquidation fee rates. The caller supplies the current observed index, an adverse-or-at-mark execution price and an executable quantity cap. Only a maintenance breach authorizes this event; an initial-only deficit does not. Cancel all pending orders and release their reservations before reduction. With a fixed execution price and fee rate, equity is affine in closed lots, while remaining progressive maintenance is convex under nondecreasing marginal rates. Surplus is concave (affine for uniform rates). Search the first positive surplus if the capacity endpoint is healthy. For an unhealthy endpoint under progressive rates, locate the first maximum by exact adjacent-lot comparisons, then search the increasing prefix if the maximum is positive. This admits an interior cure even if full closure would incur debt. Both bounded logarithmic searches use the actual wallet fill and margin authority. Equality is not restoration. If no restoring lot exists within capacity, close the available whole-lot capacity, never invent a fill or erase fractional residual inventory. All other contracts remain in the maintenance calculation. Fees are separate in the receipt and charged once through FuturesAccount.fill; realized/unrealized P&L and negative wallet/equity remain with the same accounting owner. Flat negative wallet is residual debt, not zero-floor recovery. An immutable versioned receipt binds prior state, rule, explicit inputs, cancellation IDs, signed closed quantity, both fees, outcome and after-state digest; verification recomputes the transition from the trusted prior snapshot and policy. No event-time inference, venue priority, price/capacity discovery, global optimal symbol selection or durable exactly-once execution is implied.

This explicit event API does not yet replace MarketExecutor or the Gym/trainer/inference adapters. The caller supplies causal marks, fill price/quantity, fee and funding events; it must own capacity, venue admission and event ordering. It has no external order routing, venue-derived or time-varying credit limits, time-varying margin schedules, automatic liquidation scheduling, durable external transaction log, or inference of borrowing/interest from price changes. Legacy replay modes, datasets, checkpoint formats and policy identities remain unchanged.

### Hyperliquid standard perpetual rule adapter (M1)

The first local simulation reference is the standard Hyperliquid linear perpetual DEX with USDC collateral and explicit cross margin. The objective is offline backtest and learning fidelity using pinned datasets and synthetic verification, not an exchange connection, account access, API credentials, live order routing or testnet execution. `product_accounts/hyperliquid.py` is an offline rule adapter, not a wallet or execution route. `HyperliquidRules.from_meta_bytes` checks the exact pinned SHA-256 of bounded public meta bytes, network, observed/exclusive-expiry UTC ns and selected symbol roster. Asset IDs retain universe indices and case. Explicit marginTableId is required; IDs below 50 are implicit single tiers. Explicit tables require increasing lower bounds and nonincreasing maximum leverage. Unsupported isolated-only/restricted margin-mode metadata and delisted selections, nonstandard DEXs and non-USDC collateral fail closed. Normal-mode assets can be explicitly assigned to the local collateral partitions described below. Hashes and declared times do not authenticate the venue or prove historical availability.

Initial margin uses marked notional / selected integer leverage. Maintenance integrates exact marginal rates 1/(2 * tier maximum leverage), equivalent to the continuous deduction formula. An existing exposure exceeding the selected leverage tier cap remains valued but cannot be represented as permitted expansion. Tier-boundary admission uses a conservative next-tier cap at equality pending venue verification. Both generic and venue rules reuse the exact band arithmetic; the adapter supports metadata up to 50x without changing existing account or PPO limits.

A market liquidation target is not a fill. Below maintenance, request 20% for notional above 100,000 USDC (10,000 on testnet), otherwise full size. During the account-wide 30-second cooldown after a prior partial-liquidation block request full size. Same-block ambiguity is rejected; off-lot targets are flagged, not rounded into invented orders. No dedicated clearance fee; ordinary fill fees are not inferred. Below two-thirds maintenance is only a backstop threshold, not a vault transfer. Generic minimum-restoring-lot liquidation is a different synthetic model.

The opt-in `FuturesMarginAccount.open(..., hyperliquid_rules=..., mark_time_ns=...)` uses that rule adapter with the existing exact FuturesAccount wallet and native order reservations. It admits USDC, matching ordered native contract names, unit multiplier, equal integer selected leverage and matching base maintenance; the existing contract 10x simulation ceiling and identifier constraints remain. Generic schedules and Hyperliquid rules are mutually exclusive. Position requirements use the adapter, reservation uses full remaining opening notional at the conservative ceiling, and opening/reversal admission rechecks the tier cap at the conservative mark/price. Marked over-cap exposure remains valued; reduce-only fills may reduce it. Exact position/ordinary fee accounting remains in FuturesAccount.fill. For this mode a positive position gross breaches maintenance only below the requirement (not equality). Native lot alignment is required for positions/orders/fills. The versioned local state and policy digest bind the pinned rule digest, clock, current funding receipt digests and liquidation history; legacy and tiered generic states cannot acquire rules implicitly.

The local event clock requires consecutive observed indices and strictly increasing UTC ns, never skips a UTC hourly boundary, and uses an explicitly chosen order at a boundary: mark, eligible previously reserved ordinary fills, full ordered hourly funding roster, then new decisions or liquidation. This is a conservative reproducible local ordering assumption, not a reconstruction of unknown exchange block ordering. Each HyperliquidFundingEvent supplies the dataset, symbol, exact UTC hour, oracle price and already-hourly rate (absolute cap 0.005). It is not divided by eight again. Missing, duplicate, wrong-time or incomplete events prevent advancement, ordinary fills after funding at that mark, and post-hour decisions. Explicit zero events are required even for flat assets. Wallet funding uses the existing exact signed position times oracle-price calculation, never a mark substitute or a hidden fee. Current-hour event digests distinguish equal cash payments from different inputs; historical verification also requires preserving the actual input events and prior snapshots outside this state.

`simulate_hyperliquid_book_liquidation` is an explicit local capacity model. The account derives the request using its own marked equity/maintenance and persisted account-wide partial-liquidation time. At most one selected-symbol attempt per millisecond-aligned observed event is supported. Cancel pending orders, cap the requested amount by caller-supplied simulated executable capacity and round down to whole lots; book only that exact fill with caller-supplied simulated price and nonnegative ordinary taker fee rate, through FuturesAccount.fill. Cancel-all, lot floor and single attempt are local modeling assumptions, not certified venue behavior. Zero capacity consumes an attempt but no fill, fee or partial cooldown. An actual reduction leaving inventory starts the 30-second cooldown; restore retains both attempt and partial timestamps. Retain all residual inventory/debt, including a negative flat wallet. A backstop threshold flag never invents a vault transfer or floors a loss. Receipt replay recomputes the transition from pinned prior state and exact input fields. The generic minimum-lot liquidation explicitly refuses this mode. No order book is fetched, and no actual order is sent.

The offline `product_accounts/event.py` adds the common single-event transition reused by the separate local replay and learning consumers. `HyperliquidMarketEvent` uses a closed, canonical payload with Dataset ID, pinned rules digest, caller-declared source SHA-256, consecutive event index, millisecond-aligned UTC timestamp, declared availability no later than that timestamp, complete ordered symbol rows, and a full hourly funding roster (none off-hour). Each row declares exact marked, executable buy/sell prices, one shared nonnegative quantity capacity, and an ordinary taker-fee rate. Restore and transition require the expected event digest; the caller must still authenticate the source, availability and historical event completeness. These are local synthetic execution inputs, not a reconstruction of the venue order book.

`advance_hyperliquid_event` is an immutable transition: mark/expire stale orders, process only previously reserved eligible orders in roster order at the indicated side price, cap ordinary fills by remaining exact quantity and floor capacity to native lots, apply complete hourly funding, then automatically attempt liquidation of the largest absolute marked position if maintenance is breached (roster tie-break). The selected liquidation uses only unused capacity of its symbol. At most one such attempt per event; no venue priority is asserted. IOC zero-capacity orders expire immediately; GTC zero-capacity orders remain pending. Explicit economic admission refusal (maintenance, tier cap, price/fee ceiling, actual initial margin) cancels the ordinary order without fill, fee or capacity use; malformed inputs, numerical/invariant failures propagate and abort the entire immutable event. No alternative affordable-lot search is performed. All money transitions remain owned by FuturesMarginAccount/FuturesAccount. The receipt binds prior state, pinned event, resulting state, ordinary fill outcomes, expired order IDs, remaining capacities, liquidation evidence, and exact net-equity increment divided by fixed initial wallet (including losses below zero). Receipt verification replays the same transition and compares canonical payload and digest. This event reward is not terminal liquidation/settlement certification. Optional exact decision-bound gross and per-symbol limits recheck non-reduce-only fills against actual marked exposure and post-fee equity. A risk refusal leaves fees and capacity unspent; genuine reductions remain available. The risk-aware receipt has a separate schema and pins both limits; replay must supply the same limits. Omitting limits preserves the prior event receipt identity. Existing BookState-based replay and PPO contracts are unchanged.

The immutable `product_accounts/event_tape.py` binds a sequence of 3–100,000 native observed events, their individual canonical digests and a caller-pinned whole-tape digest. Dataset/rules/ordered symbol identity, consecutive indices, increasing millisecond UTC times and complete hourly boundaries are required. Restore checks each event digest and the whole canonical tape against the external pin. This proves content consistency, not historical source authentication or completeness within an hour.

The opt-in `stateful/hyperliquid_session.py` owns numeric target execution for replay and Gym. Its config binds initial USDC wallet, ordered selected integer leverage (1–10), existing PreTradeRiskConfig, decision-known price buffer and fee ceiling, and a reserved terminal-event count. Start flat at the first observed event, applying its hourly funding roster if needed. Apply existing PreTradeRisk to current marked weights and maximum observed endpoint drawdown. A None/HOLD target retains exact inventory only when risk leaves it unchanged. Round target inventory toward zero in native lots, reserve IOC orders from current marks, and execute only on the next event. No future prices/capacity size the intent. Cross-symbol reservations and fills use roster order, without credit for unexecuted reductions. Non-reduce-only fills recheck decision-bound scaled gross/symbol limits against actual marked equity including fees. No alternate affordable-lot search; ordinary price/funding drift and intra-event drawdown are not retroactively constrained. Peak and drawdown update at observed post-event endpoints.

Actor decisions stop before the terminal reserve. Genuine reduce-only orders use the next observed event, available capacity, fees, funding and liquidation; several reserved events can retry partial closure. Nonpositive equity prevents new ordinary orders, but maintenance liquidation continues on subsequent events. A negative flat wallet is a settled loss, not floored. The session-step receipt binds projected targets, holds, submitted/refused orders, event receipts, ending account, peak/drawdown and exact fixed-capital reward. Incomplete residual settlement is an invalid endpoint, not a successful objective. State commits only after the complete step is computed.

The opt-in `evaluation/hyperliquid_dataset.py` pairs a published, independently digest-pinned MarketDataset artifact with an independently pinned canonical HyperliquidEventTape and native rules. The producer adds `hyperliquid_tape_provenance(tape)` to Dataset identity provenance before assigning the final Dataset ID. This versioned commitment covers every exact market/funding event field except the embedded Dataset IDs, breaking the digest cycle; after publication the final tape must use that verified Dataset ID in every event. The loader recomputes the full commitment and checks exact contiguous Dataset row indices, timestamps, immediate availability, ordered roster, rule validity, active/tradable/bidirectional masks, continuous clock, base-asset units and unit multiplier. The supported Dataset projection binds marks, taker fees, rule lots, explicit hourly count/due/rate, oracle price as index_price at hourly rows (including zero funding rates), and exact rational oracle-times-rate projected to binary64. Non-perpetual dividend/split/cash-interest/borrow-rate economics are refused within the window. Explicit simulated buy/sell prices and capacity are pinned by the tape provenance, not reconstructed from OHLC or bar volume. This contract does not authenticate a historical source, certify actual venue execution, fit features, select leverage, or authorize economic/live evaluation. Legacy Dataset identity and execution modes are unchanged; a previously published Dataset without this provenance is refused.

`strategies/rl/hyperliquid_env.py` is the explicit `HyperliquidPortfolioGymEnv` MultiDiscrete adapter over this numeric session and existing ExposureActionGrid semantics. Its separate versioned flat float32 observation contains only current observed market prices/capacity/fees, present hourly oracle/rate, inventory, leverage, wallet/equity/margin, peak/drawdown, fees/funding, clock/cooldown and remaining actor-event count. The environment digest binds the tape/rules/config/grid/ordered observation fields. Incomplete terminal settlement raises with the retained receipt and prevents another step until reset. Synthetic software tests exercise actual SB3 PPO learn/save/load/predict and direct-session parity. The adapter recomputes its context and validates native observation/action spaces at reset and action decode; fresh sessions cannot silently inherit changed declarations. Raw SB3 deserialization alone still has no product contract enforcement; use the dedicated bundle API below. The published mode has a distinct context schema binding the verified Dataset artifact digest alongside its tape and a separate semantic schema. A different evaluation Dataset may change the artifact/tape digests but cannot silently switch between raw and published modes. The low-level constructor field is a declaration, not proof of file verification; the evaluation entrypoints below own admission.

The opt-in `strategies/rl/hyperliquid_features.py` adds a separate feature-observation schema to the published-mode Gym. It fits all ordered local and global Dataset features on the original actor rows only: start at the first tape index, stop exclusively at the last index minus the reserved terminal events. Reuse the existing PPOFeatureNormalizer for equally weighted per-symbol local statistics; global means and scales use available actor values only, with unit scale for near-constant channels. Require usable fit values for each symbol/local feature and global feature. The immutable transform binds training Dataset, artifact and tape identities, terminal timestamp, feature-config digest, ordered symbols/names, exact fit scope/statistics/counts and channel layout. Train and evaluation views check identity, clock/availability and schema; evaluation requires a distinct Dataset/artifact and a strictly later tape, not new fitted statistics. Retrospective xa_ globals are refused. At each actor observation append symbol-major standardized local values, local availability and normalized staleness, standardized global values, global availability and staleness hours. Unavailable values are zero with separate masks; terminal feature padding is zero, without reading future or settlement-row features. Reject nonfinite float32 projections. The Gym context binds the current admitted artifact/tape and full transform; semantic identity retains the original fitted transform but not evaluation-specific artifact/tape pins. Recompute the original actor-only fit before model training and before loading a feature bundle, refusing fabricated/resealed statistics even with an identical shape. Raw and published account-only observation modes retain their existing schemas. This does not authenticate feature source causality or change existing Dataset builders.

The opt-in `strategies/rl/hyperliquid_bundle.py` now writes the separate `hyperliquid_product_ppo_bundle_v2` training/inference artifact. It reuses SharedPortfolioPPOConfig, the existing space descriptor and regular-file/private-copy/atomic-directory artifact primitives; existing BookState trainer and bundle schemas are unchanged. A caller-pinned training environment yields a fresh single-environment CPU SB3 PPO with gamma=1, fixed 64/64 tanh MLP branches and declared controls. Record the actual actor action, pre/post observation digests, reward, endpoint and complete native session-step receipt in bounded canonical JSONL. Require the requested actor-step count, at least one settled episode and at least one actual optimizer step; partial final rollout episodes are represented by their nonterminal journal rows. Terminal residual failures cannot publish a successful bundle. Fit replays all journal rows against the original pinned tape before write-once publication of manifest.json, journal.jsonl, lineage.jsonl and policy.zip; failed private staging is removed, not an authorization to retry economic work. The manifest pins file hashes/sizes, full training context, semantic context, spaces, config, completion counts and an explicit source/runtime roster. The v2 checkpoint binding includes lineage bytes and the final policy/optimizer state digests. Previously published product v1 bundles lack this evidence and are refused by the v2 loader; use the original pinned implementation for historical verification or explicitly refit for a new v2 artifact. Existing non-product/BookState PPO formats are unchanged.

`strategies/rl/hyperliquid_optimizer_recorder.py` observes the actual freshly constructed private single-environment CPU SB3 PPO instance; it does not replace PPO's collection, shuffle, loss, backward or Adam implementation. Instance-local method wrappers and forward/optimizer hooks are removed before model save even on failure. Each bounded rollout record joins the exact native actor journal row digest, float32 observation/reward projection, sampled integer action, episode start/end, old critic value and log probability to the actual stored buffer sample. Capture the actual final value prediction and observation, require the value/mask passed to GAE to match, and retain advantages/returns. Each minibatch records actual SB3 sampled indices, the digest of the six batch fields, evaluate_actions outputs and approximate KL. Recheck the batch contents at evaluation and immediately before optimizer step. Only actual matched pre/post hooks count as updates; an evaluated but unapplied terminal KL-stop batch is explicitly retained. Record exact gradient, policy and Adam state digests (including moments/counters), require optimizer state advance, and chain the state from collection through every update to the final checkpoint.

`strategies/rl/hyperliquid_optimizer_lineage.py` validates canonical bounded lineage against independently replayed native actor facts before deserialization, recomputes GAE/returns and checks evaluated KL with float32 tolerance, ordered rollout/epoch coverage, minibatch sample identity, stop conditions, optimizer counts and state chain. Training work and total trace bytes are explicitly bounded. The source/runtime roster includes the installed SB3 collection/buffer/PPO/policy/distribution/vector-env and Torch optimizer source owners used by the recording boundary. The final loaded policy and optimizer state must match the manifest's final digests. Preparation-only Study verification checks all lineage structure/joins without deserializing the model. This is observed software lineage, not independent replay of the gradients or intermediate optimizer states: intermediate tensor digests are retained, not the complete parameter/gradient tensors, and a trusted external manifest pin remains necessary. Synthetic tests compare recorded and unmodified SB3 training with the same seed and exact final state/native journal; this does not certify economic performance.

Load requires a trusted external manifest digest, the original training environment, and a separately pinned evaluation environment. A different evaluation tape is allowed only with identical rules/config/grid/ordered observation semantics and spaces; differing historical tape alone is not proof of OOS or permission to evaluate sealed data. Validate canonical bounded metadata, context/source/runtime and replay the training journal and validate optimizer lineage before unsafe policy deserialization. Read the checkpoint only from a digest/size-verified private copy; check actual PPO architecture, spaces, basic training counts, finite parameters and an embedded digest binding the original context, journal and training declaration. The embedded binding rejects an accidentally mixed same-shape checkpoint even with a recomputed outer manifest; it is not a sandbox or authentication for malicious pickle bytes. External trusted pins remain mandatory. The returned frozen policy offers deterministic evaluation replay on its bound fresh session and reconciles exact summed reward to final settled equity. No raw unbound model-load API is added. The shared product actor replay now retains all canonical step receipts, actions, exact reward, terminal account payload/digest and actual versus expected end index. Strict frozen inference still raises on incomplete settlement; the explicit comparison outcome path preserves an invalid residual endpoint instead of returning a false successful objective. The product seed Study consumes the same verified lineage. The opt-in controlled Experiment registry reuses verified cohorts and StudyStore for a bounded adaptive incumbent chain and a separate development-only freeze; see [product controlled Experiment](controlled-experiment-loop.md#product-wallet-controlled-experiment-and-development-freeze). Independent numerical gradient reproduction and separate final-test authorization remain follow-up work. Source/runtime fingerprints cover the declared owners and versions, not full executable attestation.

The opt-in `evaluation/runs/hyperliquid_published.py` is the published-only training and two-arm comparison entrypoint. It reuses `load_published_hyperliquid_inputs` before constructing a published-mode Gym and calling the product bundle fit/load. Both original training and evaluation artifacts are independently pinned; the original Dataset pin is part of the training manifest and embedded checkpoint binding, and a raw-mode bundle cannot substitute for a published-mode bundle. The comparison plan explicitly pins both artifact/tape digests, Dataset IDs and time/index windows, native rules, config/grid, model bundle, research context and the existing M2 Candidate Run implementation/runtime provenance digests. Evaluation starts strictly after the final training event with a distinct Dataset ID and artifact digest. This tests chronological separation, not provenance of underlying sources, fitted-feature causality, economic/OOS approval or a Study registration. The explicit `use_fitted_features=True` mode fits the training transform only after publication admission, persists its separate context and uses that same transform for the later evaluation environment. The comparison plan uses a distinct versioned schema and binds this switch. The default account-only published path and raw synthetic path retain their declaration preimages.

The same fresh product Gym replay owner (`strategies/rl/hyperliquid_replay.py`) runs the fixed cash/flat-code baseline and deterministic frozen PPO candidate. Both use identical evaluation context, capacity, fees, funding, risk and terminal reserve. Require the cash baseline to finish the entire window flat with unchanged initial equity and zero reward. Record each actor code, canonical step receipt/digest, exact summed reward, terminal account state and actual endpoint for both arms. Compare exact fixed-capital equity increments only when both arms reach the requested end index with complete settlement; a negative flat wallet at the full endpoint is a real settled loss, not floored. Early negative flat termination and unresolved terminal residual exposure are retained as outcomes with no comparison delta. Unexpected structural errors still abort. A bounded canonical result.json records the full pinned plan, M2 implementation/runtime digests and both arms, exclusively published via the existing atomic directory primitive. Its external digest and member roster are checked before verification; verification reruns both arms from the original verified inputs and frozen policy, comparing exact canonical result bytes rather than trusting artifact-supplied actions or totals. This is a durable software comparison, not the existing four-family Study/Bootstrap/Candidate Run result schema, significance evidence or authorization for economic/live runs. A separately versioned config-bound comparison plan can also pin the full expected PPO training config; the bundle verifies this before model deserialization.

Reference: [margining](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/margining), [margin tiers](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/margin-tiers), [liquidations](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/liquidations), [perpetual metadata](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint/perpetuals), [contract specifications](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/contract-specifications), [tick/lot](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/tick-and-lot-size), [funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding). The product-specific seed Study/prepare/analysis contract reuses M2 storage and bootstrap (see [product seed Study](controlled-experiment-loop.md#product-wallet-seed-study)). Next local work is independent numerical gradient/state reproduction where required, pre-training result-blind registration and separate research-assurance/final gates, calibrating local price/capacity/fee inputs, and defining explicit backstop/isolated-margin simulation rules. Coarse candles alone cannot prove intra-hour event ordering or book execution. No exchange connection or testnet execution is a completion requirement. The local adapter does not certify venue behavior, authenticate historical inputs, connect an account, sign orders or change prior account/replay/PPO/research identities. Isolated margin, unified/portfolio accounts and HIP-3 are excluded from this initial scope.

### Explicit local cross/isolated collateral partitions (M1)

`product_accounts/isolated.py` introduces HyperliquidCollateralPolicy and HyperliquidCollateralPortfolio for the existing standard USDC perpetual rule adapter and native supported contract names. The caller pins the complete rule digest, Dataset ID, fixed total initial USDC, selected integer leverages (within existing 1–10 and rule caps), and an ordered nonempty subset of symbols with strictly positive initial isolated allocations. Each isolated symbol has its own one-position FuturesMarginAccount; any remaining symbols share one cross FuturesMarginAccount and receive the remaining positive initial capital. If all symbols are isolated, the unallocated remainder is a separate nonnegative USDC reserve. There is no implicit transfer, mode switch, automatic collateral allocation/release, isolated-only asset admission or multiple collateral currency. Scope rule projections retain the full source digest/validity and original asset rules/IDs, and the parent binds the original complete rule identity. No duplicate margin calculator or P&L owner. This is a conservative explicitly prefunded local model for normal-mode assets, not a certified exchange margin mode implementation.

The existing FuturesAccount has an explicit scoped wallet payload with immutable positive initial allocation and signed cumulative internal collateral transfers. Its wallet equals initial allocation + net transfers + native realized P&L + funding - fees; unrealized P&L remains position-derived. Unscoped wallets and policy/receipt schemas are byte-identical and reject nonzero internal transfers. Scoped native order policy identity binds cross vs isolated mode. Scope-local reservation/admission and existing tier margins apply only to that wallet and its positions/commitments. Cross symbols still share their cross scope. A nonpositive isolated wallet or equity cannot open a new order by relying on another scope's surplus.

Explicit transfer moves USDC between one isolated scope and the cross scope (or the unallocated reserve when all symbols are isolated), at the current observed mark after hourly funding. Positive quantity allocates; negative releases. A withdrawal from a funded scope requires no maintenance breach and sufficient remaining equity to cover max(position initial requirement, gross marked notional / 10) plus all pending initial reservations and fees. Unrealized gain can therefore support an explicit permitted transfer, but it is not realized trading P&L, nor available to another scope automatically. The unallocated balance is derived from original capital less initial allocations and net transfers; in mixed mode net transfers must sum exactly to zero and unallocated balance is zero. Total wallet/equity must be unchanged by every internal transfer; actual execution and funding change only the involved scope. Flat negative wallets are retained as realized debt per scope, never netted against another's positive balance for admission or erased by closure. A caller may explicitly transfer available capital to repay a deficit, with no change to total equity. No automatic bailout, external deposit/withdrawal, fee rebate or debt write-off. Transfer receipts bind before/after portfolio, policy, symbol, exact quantity and index and are replay-verifiable.

`product_accounts/isolated_event.py` projects one independently pinned complete HyperliquidMarketEvent onto the disjoint scoped rule/row/funding rosters, then delegates to the same advance_hyperliquid_event. Every symbol occurs in exactly one scope, uses its own supplied capacity, and its hourly funding is booked once. Each breached scope may perform one existing local book liquidation attempt, with independent capacity, order cancellations and cooldown; no cancellation or forced collateral transfer in another scope. Structural failures abort the entire immutable event; no independent subset is committed. The parent receipt binds every scope result, event/policy and before/after identities, sum of native marked equity increments, flat-scope realized debt and reward divided by total original capital. Nested event rewards use their local initial allocations; never sum them as the portfolio objective. Ordinary book and partition events do not automatically invoke backstop or ADL; the explicit paired clearing API below is separate. Exact venue-wide ordering remains unimplemented.

`stateful/hyperliquid_collateral_session.py` is a raw-order immutable cursor over a caller-pinned complete HyperliquidEventTape and partition portfolio. It exposes the current observation, explicit native reserve/cancel/transfer and next-event advance; validates the current mark, clock and scoped funding receipts against the tape on every constructed/restored state. Checkpoints pin the policy, tape, portfolio and optional published artifact digest. Restore checks external expected digests and current observation correspondence; it is not a proof of the whole historical transition chain without original receipts. The published factory in evaluation/hyperliquid_dataset.py admits both artifacts with the existing verified Dataset/tape loader before opening. No active order may become eligible beyond the final pinned tape index, including during construction and checkpoint restoration; no invented final fills. Cash settlement requires reaching the end, no positions or active orders in any scope and zero flat-scope debt. Explicit release is not required for already cash-only balances. An explicit settle_terminal operation cancels all outstanding scope orders, then submits scope-local reduce-only MARKET IOC orders eligible only at the next observed event. The caller supplies exact bounded reservation price buffer and fee ceilings; decisions use the current mark and scope equity, never future event rows or another scope's collateral. Nonpositive scope equity cannot create a voluntary order; existing maintenance, liquidation and funding still run through each remaining event. Partial fills or economic refusals leave residual positions for later attempts, with no invented capacity or automatic capital transfer, and final-row cancellation creates no fills. The versioned replay receipt binds the initial and final session, policy inputs, each cancellation/submission and native partition event, and exact total equity change divided by original portfolio capital. Cash settlement requires the existing debt-free flat endpoint. The opt-in step_weights operation accepts a native HyperliquidPartitionWeightConfig, signed weights in global rule order and exact caller-supplied drawdown. It uses existing PreTradeRisk against total marked portfolio equity including unallocated cash and all scoped equity (including deficits), floors targets to native lots, and preserves exact HOLD unless projection changes the weight or emergency flattening applies. Each voluntary next-event IOC reservation uses its own scope's current positive decision equity, symbol-local index, pinned fee ceiling and current-mark price buffer; it cannot use another scope's margin. For nonpositive scope equity it records refused reduction rather than inventing decision equity; even with nonpositive parent equity, a solvent scope can submit genuine reductions. The optional risk-bound partition event requires newly submitted next-event IOC orders. It first marks every scope to the same observed event, then runs the existing native fill/funding/liquidation sequence in canonical scope order (cross then isolated). An exact parent exposure check after each tentative non-reduce-only fill includes unallocated cash, all currently marked equity, earlier completed scopes (including funding and forced reductions) and earlier fills within the current scope. Gross is the sum of absolute marked notionals, never net exposure; both gross and per-symbol ceilings use actual post-fill parent equity. A refused hard-risk fill consumes neither fee nor capacity. Genuine reduce-only and native liquidation remain available; later funding/mark changes may breach the ceiling, so this is an admission constraint, not a continuous exposure guarantee. Distinct parent/child risk receipts bind exact limits and the derived outside-scope equity/notionals; verify the child in its parent replay context, not as a standalone event. The step receipt binds config, targets, drawdown, quantities, holds, reservations/refusals, native event and endpoint. Raw legacy event/terminal payloads and explicit transfer semantics are unchanged. The opt-in stateful/hyperliquid_partition_episode.py owns the immutable actor/terminal episode over a pristine partition opening. It tracks exact parent peak equity and sticky maximum drawdown from complete observed event endpoints, never from mixed intra-event scope states. Reserve at least one actor transition and one terminal event. Terminate the actor early on nonpositive parent equity, negative equity in any scope, or zero scoped equity with an open position. The last actor step consumes the entire remaining native terminal tail; a scope may recover and close during that tail but actor control never resumes. No scope deficit may be netted against another scope to declare settlement. Fixed-original-capital reward reconciles actor and terminal increments; full-window completion is distinct from debt-free cash settlement. Pinned episode snapshots validate the clock, opening and history bounds; the complete step receipt replay is required to prove historical peak/drawdown and stop reason. The distinct raw Gym adapter strategies/rl/hyperliquid_partition_env.py uses ExposureActionGrid with HOLD separate from flat, ordered global position fields including scope index, selected/current-tier leverage, mark, prices, capacity and funding, canonical scope fields including collateral allocation, wallet/equity, native margin requirements/available/deficit, flat debt and liquidation cooldown, and parent equity, unallocated cash, gross, debt, drawdown and clock. The context pins the opening cursor, config, scope mapping, grid and schema; fresh/reset reopen independent pristine episodes. Nonrepresentable float32 observations are refused, including nonzero underflow; a committed invalid observation retains its native step receipt and requires reset. Incomplete terminal settlement likewise retains the native receipt and raises rather than providing a valid training endpoint. Real CPU synthetic PPO learn/save/load and deterministic native replay are required by the PPO Runtime gate. The separate opt-in strategies/rl/hyperliquid_partition_bundle.py, hyperliquid_partition_bundle_contract.py, hyperliquid_partition_training_journal.py and hyperliquid_partition_replay.py own write-once raw or fitted-feature partition PPO artifacts. The same SharedPortfolioPPOConfig, ActorFact and OptimizerLineageRecorder/verify_optimizer_lineage are reused with bounded actual CPU PPO (gamma=1, Tanh 64x64 actor/critic), exact actor budget and at least one completed settled episode. Canonical bounded journal/lineage, manifest member digests and sizes, selected source/runtime byte pins, final training state and checkpoint binding precede exclusive atomic directory publication; failed or incomplete observed endpoints do not publish a fit. An externally trusted manifest digest and separately pinned training/evaluation environments are required to load, with evaluation strictly later in observed UTC time and identical observation/action semantics. Semantics retain initial capital and exact scope allocations, selected leverage, full rule digest including validity, risk/fee/config, and raw-versus-published mode while excluding per-window Dataset and opening-session identity. Each tape must independently satisfy rule validity. All training actions are replayed through the native episode and joined to actual optimizer evidence before verified private checkpoint deserialization; read-only admission does not deserialize. Check pinned source/runtime before and after evidence verification, checkpoint load and frozen replay; verify actual model architecture/config, checkpoint binding and final policy/optimizer state. Deterministic replay retains exact full-window receipts and fixed-capital equity reconciliation; residual exposure or any flat scope deficit prevents comparability, strict replay refuses. Source/runtime checks are selected Python source and version evidence, not full binary or process attestation; trusted pins do not make untrusted pickle safe. Published Dataset admission remains with the existing loader. Actual raw and independent published synthetic partition Bundle cases are required without skip in PPO Runtime. Automatic collateral allocation remains separate work. The fitted feature and published comparison paths are separate explicit contracts below. Historical unscoped product payload and replay identity is preserved, but exact-source model bundles still require the original source or a new fit. Synthetic independent wallet/fee/funding and scope isolation tests are software-only. No economic/live/unused/final authorization.

The optional `strategies/rl/hyperliquid_partition_features.py` owner fits the existing PPOFeatureNormalizer and global-feature statistics only on available values in the declared training actor rows, excluding terminal reserve rows. It refuses declared upstream normalization and retrospective cross-asset globals, pins the training Dataset artifact, exact tape, feature roster/config and fit range, and exposes a separately versioned observation suffix with standardized values, availability and staleness. The later view requires a distinct strictly later Dataset/artifact and the same frozen transform; training admission recomputes the original actor statistics, never evaluation statistics. Terminal suffix is zero; nonrepresentable float32 features fail with native committed-step evidence. This checks normalization scope, not upstream feature causality or venue-data authenticity. The raw observation payload stays unchanged; exact-source Bundles still require the pinned original source or a refit.

`evaluation/runs/hyperliquid_partition_published.py` admits the independently pinned Dataset/tape and partition policy before constructing the native Gym or fitting features. Its comparison plan binds both published input identities, configuration, grid, registered PPO config, Bundle and implementation/runtime/research context. Frozen candidate and explicit flat-USDC baseline use the same allocation and exact native event/terminal owner. The baseline must remain settled, submit no actor order and retain original equity with zero reward; candidate full-window residual positions/debt are retained but suppress the comparison delta. The result is bounded canonical write-once evidence, verified by complete deterministic replay of both arms against external plan/result pins. Actual raw and fitted published comparison and fitted Bundle cases are mandatory in PPO Runtime. No economic edge, unused/final-data authority, or live authorization is established.

`evaluation/experiments/hyperliquid_partition_study.py` and `hyperliquid_partition_study_samples.py` implement an explicit development-only fixed-seed cohort over the existing published comparison. Prepare with an ascending unique registered seed/Bundle roster, pinned research context, inputs, controls and bounded bootstrap/interval budget; independently admit every Bundle without deserializing a policy or running evaluation. The existing StudyStore and mutation lock publish a single start, each exact seed comparison and complete or incomplete summary; exceptions preserve the committed prefix and a failure record, with no silent retry. Regenerate each native episode from its action codes, compare every canonical receipt and terminal state against the pinned event tape, and reconcile each interval including the entire terminal tail to total original portfolio capital. Never sum differently normalized local scope rewards. The flat-USDC baseline must remain settled at original capital, with zero reward and no order; common environment and financial baseline identities bind the cohort. Invalid candidate endpoint retains its equity/debt evidence and suppresses median/worst-seed comparison and bootstrap; irregular event clocks or fewer than two blocks also suppress bootstrap. Paired fixed-capital interval bootstrap is descriptive software evidence, not economic research significance or final-test approval. Reverification replays all seeds and compares canonical stored bytes under external plan and summary pins.

`evaluation/experiments/hyperliquid_partition_experiment.py` and its pure contract module reuse this StudyStore and replay-verified child cohorts for a bounded append-only development registry. Only feature mode, PPO total timesteps, or rollout/batch layout may change in one registered factor; the financial baseline, seed roster, dataset, risk and all other controls remain fixed. Repeated configurations or training Bundle identities are refused; candidate must be prepared before its one registered execution starts. Complete-history digest and incumbent pins are checked before mutation, with child locks and metadata snapshot rechecks. Exact paired seed gains and cohort median must strictly improve over the incumbent, and every candidate must settle with positive equity; incomplete results are inconclusive. Failure retains the exact committed prefix without scoring it. Freeze selects only an improved incumbent after all registered trials are terminal and no failure/incomplete endpoint remains, otherwise records no candidate. Read-only verification reconstructs the whole history from pinned child evidence. The distinct development Freeze cannot authorize final evaluation and is not the existing four-family StudyFreeze. Actual synthetic PPO seed Study, budget/feature Experiments and failed-child-prefix cases are mandatory PPO Runtime checks. No new monetary or optimizer authority is introduced.

### Explicit paired liquidation clearing (M1)

The opt-in `product_accounts/liquidation_clearing.py` owns immutable two-account clearing evidence, reusing the native futures wallet and book-liquidation verification. Both account identities, currency, dataset and observed clock are pinned; pending reservations must be cleared and hourly funding complete. Flat realized debt payment requires no positions or remaining owned collateral and spends only declared available fund cash, up to the debt and payment cap; insufficient funding retains debt. Backstop requires the exact native book receipt crossing the strict threshold. It moves every remaining position in that scope at the observed mark through paired native fills, transfers signed residual equity through equal and opposite cash legs, and checks the receiving vault's native leverage, tier and margin admission. Partial book fills and fees are retained. ADL requires an exact pinned observation tape, a negative-equity position and an explicitly supplied healthy profitable opposite position. It reduces both sides at the previous observed mark in bounded whole lots, limited by inventory, capacity and the quantity required to restore equity. Both position and combined equity conservation are checked. No fees, counterparties, funding or venue-wide ranking are inferred. The native wallet records external clearing cash separately from realized P&L and funding; a sticky clearing-operation count also records zero-cash ADL. Legacy unmodified account payloads retain their schema. Restore and receipt replay require trusted external pins; callers must carry both after-states forward.

`product_accounts/credit_clearing.py` provides explicit same-asset debt payment after debtor free assets are exhausted. A separate debt-free donor supplies only available units, bounded by debt and cap; native repayment consumes interest before principal. There is no implicit FX, borrowed donor funding or debt forgiveness. Combined marked equity and per-asset payment/debt changes reconcile exactly.

`stateful/hyperliquid_partition_clearing.py` applies a verified paired receipt to one selected scope of an independently pinned parent. It derives scoped ADL evidence from the parent tape and checks backstop book evidence against the current observed row. Other scopes and unallocated capital remain unchanged; the external counterparty's equity change offsets the parent change. This is external clearing, not an ordinary trading reward or successful objective endpoint. Ordinary partition/multi-collateral episode restore refuses sticky external clearing history; ordinary events and PPO do not invoke these APIs. The paired primitive alone does not serialize independent callers. The batch registry below serializes cooperating users of one designated PostgreSQL database. The local assumptions are informed by public [liquidations](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/liquidations) and [auto-deleveraging](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/auto-deleveraging) descriptions. Actual vault allocation, venue-wide ADL priority and complete block-order reconstruction require separately pinned source fixtures and conformance evidence. No exchange execution or economic authority is granted.

The optional clearing_batch.py binds a trusted immutable roster of 2–256 named native accounts at one observed Dataset/index, settlement currency and product family, with consistent common-symbol marks and units. Scoped futures require an explicit owner identity; external clearing between members of the same registered owner is forbidden. Duplicate opening state digests are conservatively refused, not proof of ownership. In the default fixed-clock mode, backstop evidence and ADL tapes are registered in the original plan. Each operation pins its contents, unique ID and expected prior head. Only latest roster snapshots supply the participants. Existing native pair owners execute the four clearing kinds; whole-batch equity and unchanged nonparticipants reconcile.

The separate evaluation/clearing_registry.py uses only PostgreSQL in an explicitly designated clearing_registry database and clearing_registry_v1 schema, separate from market data and PPO evidence. Setup is explicit and idempotent; no SQLite fallback or implicit migration. A registry has a unique batch ID and one frontier row. Registration atomically claims each account ID and exact opening state digest under database-wide uniqueness constraints, preventing reuse of these identities in another batch. Independent batches can execute concurrently. The writer uses READ COMMITTED, SELECT FOR UPDATE on the batch frontier, then replays the whole canonical native history from the original trusted typed plan. Only the latest replayed states can supply both participants. The receipt insert and count/head/byte-total compare-and-swap update commit in one synchronous transaction. Exact operation-ID retry returns the original verified commit, while conflicting ID reuse and stale new requests are refused. Read uses REPEATABLE READ READ ONLY for one consistent snapshot, without taking the writer's row lock. Both successor identities, claims, schema/version, logged tables and bounded canonical evidence are checked; fsync, full_page_writes and synchronous_commit must be on. No automatic retry follows an ambiguous connection error: the caller can repeat the identical pinned operation to recover its committed result. A caller's independent head pin detects rollback of a coherent prefix. Restart needs the original typed plan including states, rules and evidence. Real PostgreSQL tests exercise shared-fund competition, process exit before/after commit, frontier/journal rollback, duplicate capital registration and independent batch concurrency. The mandatory software CI runs them on a dedicated PostgreSQL service without skips.

The opt-in clock-enabled clearing batch uses the distinct local_clearing_clock_plan_v1 identity. It is limited to standard native Hyperliquid USDC accounts, including explicit cross/isolated scopes, with the same metadata source/network/validity and matching common-asset rule values. Register exactly one aligned observed tape per scoped rule roster, covering the opening row and optional immediately prior ADL row, and a bounded future window. Opening marks and hourly funding receipts must match the pinned current row; conflicting overlapping prices, fees, capacity and funding observations are refused. A ClearingClockRequest advances exactly one next index under the same PostgreSQL frontier lock and operation-ID chain as paired payments. All accounts are marked before processing. Each account's native funding and one book liquidation attempt use the same observed row; available execution capacity is shared by symbol across all members and reduced in canonical account-ID order. There are no ordinary orders. Native event receipts bind the original observation digest and clipped remaining-capacity event. Reconcile the exact aggregate mark P&L, hourly funding and actual liquidation execution-price/fee delta separately; no new external cash appears at a mark. The current backstop evidence is derived from the actual native funded pre-liquidation state and receipt. It is removed when its account changes or the clock advances. Paired backstop/ADL and realized debt payments continue on current states; acquired positions and remaining fund capital persist into later rows and funding. The entire clock operation, including every account successor, is one journal/frontier transaction. Local account-ID capacity priority is not a venue-wide liquidation ordering. Tests include multiple scoped rosters, future-price perturbation, second-hour funding after a vault transfer, ADL followed by new marks, clock/payment writer competition, process exit rollback and resealed history refusal. Fixed-clock payload identities and the default mode remain unchanged.

The separate opt-in product-clock plan (local_clearing_product_clock_plan_v1) extends the same fixed roster and PostgreSQL journal to native credit and generic owned-collateral futures, without changing Hyperliquid or fixed-clock identities. Each member registers an explicit CreditClearingClock or MultiCollateralClearingClock from stateful/clearing_product_clock.py with its own pinned native policy and aligned consecutive tape. Within a batch all members use the same product family and settlement currency; matching symbols share one market observation and execution capacity. Opening/current marks, credit borrowing observation and collateral observation/funding roster are verified against the registered tape. Overlapping market rows, conversion observations and credit interest rates must agree. No ordinary orders, new borrowing, or automatic sale. The previous observed credit rates and exact ACT/365F elapsed interval accrue on the actual outstanding principal, including principal reductions from earlier in-kind clearing. Generic multi-collateral advances actual futures marks, collateral marks and funding through the existing native event owner. Native liquidation attempts consume remaining per-symbol capacity in canonical account-ID order. The receipt separately reconciles exact marked equity, credit interest, futures funding and execution-price/fee changes; no external rescue cash is treated as market P&L. Explicit ClearingCollateralSaleRequest sells only owned current-row units through convert_collateral; aggregate consumed units from all native inventories are checked against one shared conversion capacity, including opening consumption, and reset only at the next observation. It has no purchase or new borrowing semantics. Debt payment still requires flat positions and no remaining inventory. Every sale, clock advance and paired repayment shares the same locked PostgreSQL frontier and full replay. The new real PostgreSQL tests verify principal/interest after repayment and restart, competing collateral sales, shared capacity exhaustion, next-row replenishment of observed capacity, transaction rollback and idempotence.

The optional reserve-account roster adds local_clearing_capital_lifecycle_plan_v1 and lifecycle commit identities over any supported fixed or observed-clock batch. All restricted reserves are fully pre-registered native accounts with declared distinct account identities and opening state claims; their economic equity is included from genesis, including their later marks. Reserve futures must be flat, nonnegative cash and no owned collateral; credit reserves must have no liability. A ClearingCapitalTransferRequest transfers exact available settlement cash or same-asset debt-free credit units from a restricted reserve to an active different-owner member via the native paired accounts in product_accounts/clearing_capital.py. A futures recipient may retain healthy positions, but cannot have negative wallet or a maintenance breach and must be admissible after the transfer. Credit recipients must be debt-free. Cash legs use the existing external clearing field (not original capital, P&L, fee or funding); in-kind transfers change both native free balances without borrowing or valuation-only cash. Combined equity is conserved. Insufficient reserve rejects the entire amount rather than clipping. Explicit ClearingMembershipRequest activation changes a positive restricted reserve to active without moving capital, after which it cannot be used as a restricted reserve. Restricted and retired members cannot participate in ordinary paired clearing or collateral-sale requests. Retirement requires zero free assets/cash, no debt, positions, inventory or pending orders; it permanently disables the identity without removing its snapshot or releasing its database registration claim. No reactivation or deletion. Both restricted and retired members remain in the same pinned clock roster. All role transitions and transfers share the same locked PostgreSQL frontier, exact idempotency and native replay. Lifecycle state is bound in every opt-in commit; earlier non-lifecycle payloads are unchanged. This is planned, finite replenishment and activation/retirement of pre-registered capital, not admission of unregistered deposits or proof of beneficial ownership.

The optional Hyperliquid documented-priority profile in product_accounts/hyperliquid_documented.py binds the 2026-12-04 JST official Markdown sources (liquidations, ADL, funding, margin tiers and margining) by raw SHA-256. Opt in with ClearingBatchPlan.documented_priority only for the native Hyperliquid observed-clock roster. It rejects duplicate owner/symbol registrations, derives the newest actual partial-liquidation timestamp across each declared owner's scopes from the previous committed row, and supplies a versioned native book receipt context only if newer than the target scope's local history. The native rule owner determines the 30-second cutoff; no fake local attempt is written, no same-row propagation, no zero-fill cooldown. Backstop evidence replays the native book context; authenticating its owner history requires the complete pinned batch replay, not the child receipt alone. The independent account/ordinary partition/PPO paths keep their prior semantics and payload identities.

In this mode explicit named bilateral ADL requests are refused. ClearingRankedAdlRequest ranks active distinct-owner profitable opposite scopes with positive equity and native admission, by mark/entry times absolute marked notional/scope equity, descending score then ascending account ID. Different eligible full rule rosters fail closed rather than silently bypassing a candidate; only one highest-ranked candidate is executed per operation by the existing paired ADL owner at the prior observed mark, with actual whole lots and supplied cap. Failure of that candidate is not permission to choose a lower one. Replay recomputes the rank and both ledger successors, including after a partial ADL; PostgreSQL retains the exact ranked receipt in the same locked frontier. This implements a local interpretation of the published formula over the registered population, not an exchange-wide ADL queue, guaranteed solvency, block reconstruction, owner authentication or historical execution. Absolute notional, scoped denominator, ties, selected population and observed event ordering are explicit local assumptions. Ordinary non-clearing PPO source pins still require their original source or refit even when payloads match.

Public API conformance also uses the raw source-pinned fixture tests/fixtures/hyperliquid/mainnet-meta-20261204.json (see its README). Five actual mainnet asset table and lot-size definitions are checked using independent piecewise Fraction formulas at and around tier boundaries. The artificial time/quantity inputs test software only. Current generic native accounts retain the 10x selected leverage ceiling and restricted symbol syntax; parsing full venue metadata is not permission to enable every asset or leverage. The local lower-bound-inclusive tier admission cap is conservative pending exact venue boundary evidence. The default generic credit event model retains previous-rate ACT/365F. The opt-in CreditEventPolicy.binance_hourly_interest enables a distinct documented interest-clock contract, with a semantic profile digest from product_accounts/binance_interest.py. Sources are the official [2026-04-30 announcement](https://www.binance.com/en/support/announcement/detail/96692c075f7642e99b28eb7e86c49f94), [FAQ](https://www.binance.com/en/support/faq/detail/360030157812) updated 2026-06-16, and public [Borrow and Repay API specification](https://developers.binance.com/en/docs/catalog/core-trading-margin-trading/api/rest-api/borrow-repay), checked 2026-12-04 JST. The profile pins the interpreted semantics and source URLs/dates, not raw signed venue data. Before 2026-04-30 08:00 UTC, first charge is a full hour; at/after cutover, use the observed borrow timestamp floored to seconds and the fraction of the next hour remaining. Round each explicit asset charge upward to eight decimal places using exact Fraction arithmetic. The announcement example yields 0.01945556 on 10,000 quote units at 0.0004% hourly and 05:30:49; the FAQ's later worked sum has inconsistent last digits, so the explicit ceiling rule is authoritative for this local model. Current-row hourly rates must be separately supplied for the full quote-first roster; annual rates must be zero. Tape/state/policy/receipt identities version the opt-in, and no UTC hourly boundary may be skipped. Intra-hour marks charge nothing periodically. At a UTC hour use that row's observed rates on outstanding principal, not accumulated interest, before native maintenance and liquidation. The native credit ledger records both first and periodic charges; no parallel interest balance. Explicit borrow_binance_credit requires a current observation pin, native static borrowing admission including actual first charge and post-charge maintenance, no ordinary orders; a borrow exactly on the hour follows periodic charging on the old principal. Existing explicit native repayment remains interest-first; precharged interest is not refunded. Existing dynamic borrowing restrictions remain (no explicit new dynamic borrow). Borrow receipts can be independently replayed from pinned native prestate and observation. Credit clearing clocks support periodic interest on opening funded/debt states and actual subsequent repayment using the same PostgreSQL frontier; no new loan originates inside the clearing batch. Standalone explicit borrow is a native receipt, not a PostgreSQL origination service. The published ACT/365F Dataset binding v1 is unchanged. The original explicit-only hourly policy continues to refuse published Dataset admission, ordinary orders and target/PPO sessions. The distinct binance_order_execution opt-in described below admits raw and separately bound published hourly target/PPO paths. No actual rate discovery, BNB fee conversion, portfolio margin, per-loan/aggregate rounding certification, exchange liquidation priority, authenticated account request, or economic/live authority. The rule for exact-hour borrowing and the ordering of simultaneous settlement/borrow/repayment are declared local interpretations.

The separate CreditEventPolicy.binance_order_execution opt-in requires binance_hourly_interest and binds a distinct policy digest. Only next-event IOC ordinary orders are admitted; GTC and explicit borrowing with pending orders are refused. Reservation uses current observed hourly rates and a conservative full-hour first-charge estimate, including the per-fill rounding bound for shared quote debits. It consumes no principal, cash, interest or fees. This is a decision-time estimate, not a promise of future rates or liquidity. At the next pinned row, mark and existing-principal periodic interest precede maintenance and fills. Actual deficit borrowing is attributed to the native trade, charges the first interest before received-unit repayment, and includes that charge in the static and dynamic credit admission and actual post-fill portfolio risk. Each rejected whole-lot candidate leaves no loan, fee or interest; the existing bounded affordable-lot search selects the largest valid fill. Native fill receipts bind actual hourly rates/time and exact quote-first borrowed units and on-borrow charges; independent equity reconciliation separates trade mark-to-execution loss, execution fee and marked first-interest cost. Subsequent periodic interest uses only outstanding principal. Auto-repayment consumes actual receipts interest-first. All economic updates remain in the native ledger. Existing explicit-only hourly and default ACT/365F identities are preserved.

Raw and published CreditTargetSession and CreditPortfolioGymEnv support the new order policy with separate versioned context, step and observation semantics. The observation replaces annual rates with observed hourly rates, adds seconds to the next UTC hour and cutover regime, and retains static/dynamic limits, existing risk and exact HOLD. No future rates are read by the actor. The same terminal cash-only oracle applies: sublot residual base interest/debt is not rounded away or written off, and incomplete endpoints cannot publish a successful training bundle. A real CPU synthetic PPO bundle test uses multiple actual complete episodes, requires positive on-borrow charge in the actor journal, verifies exact optimizer lineage and later frozen replay, refuses legacy annual semantics at an otherwise identical later clock, and rejects a resealed falsified charge before checkpoint deserialization. Include binance_interest.py in the existing source-runtime closure. The separate local_credit_binance_hourly_dataset_binding_v1 commits the complete non-circular policy/tape preimage (including quote-first hourly rates, source digests, observations, execution terms and dynamic credit constraints) to the Dataset identity. The existing Dataset borrow_rate field has annual units and must be zero throughout the used window; actual hourly rates come only from the independently pinned native tape, never a conversion of annual rates or bar duration. Existing exact Dataset/tape artifact, UTC timestamp/availability, units, mark/fee/lot/mask and unsupported-economics gates are retained. A separate hourly feature transform/view identity and raw/fitted static/dynamic observation/context/semantic schemas bind mode and actor-only training fit. Later feature views require the same interest mode, distinct Dataset/artifact and strictly later time, using the original frozen fit. The comparison plan refuses mixed interest policies before model load. Published comparison and seed Study replay use the existing native owner; hourly sample extraction recognizes only the matching step/event schema and exact terminal hourly rates/borrowing observation, and reconciles all event deltas (including first/periodic charges and reserved settlement) to fixed-capital rewards. This extractor consumes replay-verified receipts, not arbitrary caller-forged proof. The Study retains incomplete seeds without a successful median/bootstrap. Real synthetic CPU PPO verifies raw/fitted published comparisons, positive first-charge training evidence, separate later inputs, frozen features, resealed comparison refusal, two-seed read-only preflight and deterministic Study verification. Use two terminal reserve rows in the joint long/short software fixture: selling one owned asset may need a later row before its proceeds fund a separate debt cover. No anticipatory sale proceeds or relaxed cash-only terminal oracle. The opt-in CreditTargetSessionConfig.terminal_fractional_settlement (default false) is a local approximation for practical cash-only termination, not an exchange sublot-order specification. After the existing ordinary terminal IOC fills and maintenance handling, close a complete nonzero net position smaller than its native lot, at the actual current observed side price and fee, using only remaining row capacity and already available asset/cash units. Sell owned fractional balances before buying to cover, in stable roster order. Respect the configured fee ceiling and native credit admission/maintenance; no borrowing or new exposure, no rounding away liabilities or free inventory, and no fractional conversion after a liquidation attempt. A refused fractional close consumes no capacity or capital. The ordinary same-asset repayment sweep completes net-zero balances; any remaining debt/inventory still makes the endpoint invalid. Version the opt-in configuration and terminal event receipt, explicitly record fractional fills and exact marked equity/fee/capacity changes; the normal event delta and Study rewards include the approximation without another ledger. Prior default mode identities remain unchanged. Actual synthetic hourly Controlled Experiment uses positive base and quote rates, the fixed fractional policy for both cohorts, two seeds and independent bundles, changes only declared training budget, verifies recorded fractional charges/settlement, prepares and runs both Studies, registers a decision and verifies the development-only freeze. No exact exchange fidelity or demonstrated economic profitability is required for this software test; no live authority or unused-data/final evaluation authorization is granted. Clock-enabled clearing batches remain restricted to no pending orders and do not originate new loans. No venue-wide execution certification or real/economic authorization.

This remains a fixed roster and single-product batch in a trusted designated database. Account IDs and opening snapshots are conservative registration claims, not authenticated ownership. Neither duplicate registration under invented identities and changed snapshots nor using another database with the same actual capital is globally preventable here. No unregistered external capital injection, dynamic roster replacement, ordinary trading, cross-product netting, automatic actor reward, live routing or economic authority is introduced. The former local SQLite development prototype remains in Git history only; the PostgreSQL implementation does not migrate any existing SQLite files.

### Owned multi-asset collateral with one settlement currency (M1)

`product_accounts/collateral.py` defines the opt-in generic owned-collateral policy, observed prices and immutable non-quote inventory. The policy pins Dataset ID, source digest, settlement currency and ordered unique non-quote assets. Per asset declare initial native units (nonnegative), maximum eligible units (nonnegative), and exact initial and maintenance valuation ratios satisfying 0 <= initial <= maintenance <= 1. A cap restricts margin credit, not ownership or full economic value. At least one initial holding is required. Current observations pin policy/Dataset/source and processing index, exact positive mark and adverse-or-at-mark bid/ask conversion prices, shared nonnegative executable units and quote fee rate in [0,1]. A new mark requires a separately pinned complete observation with the corresponding strictly advanced index; no old or future observation is substituted. These are caller-supplied local inputs; no provider authentication or inferred FX rate.

FuturesAccount remains the sole settlement cash and derivative position ledger. The optional inventory owns native nonnegative collateral balances, original observation, current prices, per-mark consumed conversion capacity, cumulative signed gross quote conversion cash and nonnegative conversion fees. Opening requires pristine inventory and nonnegative initial cash; original capital is initial cash plus full marked value of initial units, positive and invariant. Wallet = initial cash + realized derivative P&L + funding - derivative fees + gross conversion cash - conversion fees. Economic equity = wallet + derivative unrealized P&L + sum(owned units * current mark). Initial and maintenance margin equity instead add sum(min(owned units, cap) * mark * corresponding ratio) to wallet + unrealized P&L. Haircuts/eligibility never reduce economic equity or create realized P&L. Existing initial margin reservation and post-fill checks use the initial credit; maintenance breach and minimum-restoring-lot liquidation use the separate maintenance credit. No new liquidation optimizer. Both uniform and existing fixed-progressive generic margin requirements remain valid. The standard Hyperliquid rule path and existing USDC collateral partitions reject this generic mode; no implicit migration, partition combination or portfolio-margin certification. Legacy wallet and policy payloads remain unchanged.

`collateral_conversion.py` applies a caller-selected signed native quantity at the current pinned observation's buy/sell price and fee rate. Both sides consume the same remaining asset capacity; never sell more than owned or buy with negative resulting quote cash. A purchase cannot violate existing initial/maintenance admission or consume the reserved quote fee buffer. Explicit sale of owned collateral is permitted even while breached; adverse execution and fees may reduce equity, but never increase quote debt. No automatic purchase, sale, loan, deposit, withdrawal or conversion inferred from marks. Each conversion verifies exact economic-equity change quantity*(mark-execution_price)-fee and has a replay-verifiable receipt binding prior/next state and current observation. Initial-mark inventory change and used turnover uniquely determine its initial conversion cash and fees; restore verifies these identities and bounded canonical payload/digests. Later snapshots require trusted external state pins; historical authenticity needs replay of original transitions. Quote settlement deficits survive liquidation even if non-quote collateral makes total marked equity positive. The native `cash_settled` financial predicate requires no positions, no orders, no remaining non-quote units and nonnegative quote wallet; it does not prove a full replay window. No automatic sale, backstop or debt forgiveness. Generic multi-collateral margin is distinct from Hyperliquid Portfolio Margin, which requires additional venue-specific LTV/borrowing/interest/maintenance and liquidation policies; those venue-specific contracts remain follow-up work; the generic owned exposure and allocation controls below are separate opt-in local policies. Synthetic exact arithmetic tests only; no economic/live/unused/final authorization.

The opt-in generic `product_accounts/collateral_event.py` and `collateral_tape.py` fix a complete uniform-rate LinearContract roster, initial settlement cash, owned-collateral policy, ordered per-contract LiquidationRule (lot, fixed ordinary and separate forced fee rate, index validity), and a bounded 3–100,000 event sequence. This explicit raw-order path does not admit tiered margin schedules or native Hyperliquid/USDC-partition modes. Every event commits one causal UTC observation timestamp and availability, exact derivative mark and adverse-or-at-mark executable buy/sell prices, executable capacity in contracts, optional single close-assigned funding price and rate per contract, and a full current index-matching collateral observation. A tape requires constant Dataset/policy/rosters, consecutive absolute indices and strictly increasing timestamps; preflight the complete rule window. No inference from OHLC, volume, future collateral price or funding cadence. Native quantity projection must preserve the pinned lot. Opening applies first-row funding only to flat positions.

The event transition marks both derivative and collateral state, expires stale orders, processes eligible previously reserved MARKET orders in symbol order, floors each fill by remaining capacity and exact lot, charges actual quote fees including contract multiplier, expires unfilled IOC remainder, and records native admission refusal without imaginary fees or fills. The default v1 policy retains one capacity-limited ordinary attempt. Explicit affordable_ioc_lot_limit (native integer 1–1024) opts into v2: only after a non-reduce-only IOC fill is refused for initial margin, try smaller whole lots in descending order through the same immutable native fill authority, choose the largest admitted quantity, and expire the remainder. The search bound is checked before fallback; if exceeded, abort the transition rather than truncating or inventing a fill. GTC, reduction-only orders, other economic refusals and structural errors retain their original behavior. No fees or capacity are consumed by rejected candidates. The option changes the policy digest and published Dataset provenance, not the v1 payload or existing account schema. Structural failures abort the immutable transition. Then apply explicit close funding once to each indicated contract. If breached, cancel pending orders via the existing generic forced-reduction owner and attempt one minimum-restoring-lot liquidation of the largest absolute marked position (roster tie break) using the same remaining capacity. This is a fixed local ordering, not a venue liquidation priority. Explicit `liquidation_capacity_fallback=True` opts into event policy v3 independently of affordable-IOC mode: rank only positions with at least one executable whole lot, retaining largest absolute marked notional and roster tie-break. If all are blocked, preserve the old zero-fill attempt and residual-breach/cancellation receipt. At most one forced attempt per event remains. Default false preserves v1/v2 behavior and payloads; published Dataset provenance binds v3. This is not a venue liquidation priority or guaranteed restoration. No automatic collateral sale or same-event future borrowing. Receipts bind policy, observed event, prior/next state, fills/expiry, liquidation, remaining capacities and exact economic-equity delta divided by original full marked capital. Separate current-mark collateral conversion receipts must also be included when reconciling a complete trajectory; event rewards alone exclude conversion between events.

`stateful/multi_collateral_session.py` is an immutable explicit-order cursor with pinned tape, policy and optional published Dataset artifact. Reserve validates the current native order and lot and never schedules beyond the tape. Advance consumes exactly the next observed row; restore checks external tape/policy/session/optional artifact pins, original and current collateral observations, current derivative marks, funding roster and native state. It is a snapshot check, not proof of unobserved historical receipts. Conversions use only current observed prices and remaining collateral capacity. At the end no new order or collateral purchase is allowed; explicit sell and cancel can complete settlement without invented derivative fills. The opt-in `settle_terminal` operation consumes the remaining observed tail: cancel pending orders, reserve next-row reduce-only IOC closes with an explicit current-mark price buffer and pinned fee ceiling, retry partial/refused closes on subsequent rows, and only when derivatives are flat sell owned collateral against the current unused observed capacity. Nonpositive economic equity cannot originate an ordinary order with fabricated positive decision equity; the native maintenance transition still applies. No future quotes or capacity enter order submission, no extra terminal row, loan, forced deposit or forgiveness. Include final-row conversion and cancellation, and retain residual positions, holdings and debt. The separately versioned terminal receipt binds the starting session, buffer, cancellation/order IDs, conversion and event receipts, ending session and exact gross-equity increment divided by original gross capital; verify by replay. Completion requires full-window end and the native cash-settled predicate (no positions, orders, non-quote holdings or quote debt). Explicit normal conversions and old session/event payloads are unchanged. The caller must retain receipts for full historical proof. The explicit step_weights operation additionally accepts an immutable MultiCollateralWeightConfig and caller-supplied exact drawdown. The existing PreTradeRisk projects signed derivative weights using total marked economic equity (including owned collateral), not haircut-adjusted margin credit. Native contract multipliers and lot sizes convert approved targets toward zero; None preserves exact inventory unless the risk projector changes that weight. Only decision-known marks and equity determine next-event IOC orders, with the pinned ordinary fee rate and current-mark price buffer; native margin admission remains independent. For these orders the existing exact HyperliquidFillLimits exposure arithmetic is reused: after each tentative fill, check aggregate gross and each absolute marked notional against actual post-fill economic equity, including prior same-event fills and fees. A hard-risk refusal commits neither fill, fee nor capacity. Genuine reduce-only fills remain possible during drift, and mark/funding/liquidation may still change exposure; this gate does not guarantee continuous exposure limits. An explicit risk-bound advance admits only newly submitted next-event IOC orders and its versioned event receipt binds the externally supplied limits. The step receipt binds config, requested/approved weights, drawdown, exact target quantities, holds, refusals, native event and endpoint; replay requires the same config. Raw explicit orders, GTC and earlier unbounded event identities are unchanged. The raw step deliberately does not own drawdown history. The opt-in stateful/multi_collateral_episode.py owns a distinct immutable episode config and state over a pristine verified opening cursor. Reserve at least one terminal event and at least one actor transition. Start peak at original gross marked capital; update the running peak and maximum drawdown (capped at one) after each atomic native event and each explicit terminal conversion, including intermediate terminal rows, not intra-fill arithmetic. Use the previous observed maximum drawdown in the next numeric weight decision. The last actor action consumes the remaining reserved tail using the existing terminal settlement; nonpositive observed economic equity triggers that tail early and cannot resume actor actions. Reward is exact endpoint economic-equity change divided by original capital and reconciles actor plus terminal rewards. Full tape end is termination, but only the existing debt-free cash-settled predicate permits a valid objective endpoint. Versioned episode snapshots bind config, native session, peak, drawdown and actor count, require external expected tape/policy/config/session-artifact pins and validate state/clock/risk-history bounds; a snapshot alone cannot prove the historical peak or drawdown without replaying the original step receipts.

`evaluation/multi_collateral_dataset.py` admits a verified derivative MarketDataset artifact and independently pinned exact event tape and policy. The Dataset identity preimage commits all rule, allocation, derivative/funding and collateral-observation fields except the recursively embedded Dataset IDs and their derived digests. After identity assignment rebind those IDs/digests; an altered quote, cap, source, fee or collateral quantity cannot be substituted by merely resealing a tape. Derivative Dataset volume unit is CONTRACTS; multipliers, mark, lot, ordinary fees, funding due/count/rate/price product and funding oracle must match exact event projections. Require continuous calendar, observed row availability, active bidirectional symbols and no unsupported carry/corporate-action/execution constraints. Non-quote collateral prices and capacities are exact sidecar data committed by Dataset provenance, not fabricated feature columns. The published factory admits both pinned artifacts before opening the same native cursor. Generic mode, no multi-settlement, source authentication, economic/live/unused/final authority or new-mode learning claim.

The opt-in strategies/rl/multi_collateral_env.py exposes a separate raw float32 observation schema and ExposureActionGrid over the same episode. Ordered per-contract fields describe native quantity, marks, entry, signed notional per original capital, directional leverages, multiplier, maintenance and lot rules, current execution prices/capacity, fees and explicit funding. Ordered collateral fields describe owned units, current mark/buy/sell, remaining conversion capacity, eligibility cap, initial/maintenance ratios, gross value and fee. Account fields distinguish settlement wallet, economic equity, initial/maintenance credited equity and requirements, available margin, gross exposure, maintenance flag, derivative/conversion fees, funding, peak, maximum drawdown, elapsed observed seconds, remaining actor events and termination. No future observation, hidden portfolio-margin accounting or collateral allocation action. The grid's zero code is exact HOLD subject to existing hard projection; the explicit flat code is separate, and long and short target extrema obey their own contract leverage and configured per-symbol ceiling. Nonrepresentable float32 values including nonzero underflow are refused. Context binds the opening cursor (including independently verified Dataset artifact if provided), policy, config, ordered observation fields and grid. Reset/fresh produce independent pristine episodes, step delegates once to the episode and poisons after a committed invalid observation or incomplete endpoint, retaining the native receipt. UnrepresentableMultiCollateralObservation carries the exact committed MultiCollateralEpisodeStep (or no result if reset fails); the same fail-closed behavior applies to raw, fitted and joint allocation observations. Synthetic real CPU Torch/SB3 rollout/update/save/load and deterministic native receipt replay are software checks; the PPO Runtime lane requires the specific smoke case without skip. The raw environment also provides a window-independent semantic payload that removes only per-window Dataset IDs, rule index-validity coordinates and the opening cursor pin while retaining rule source, exact initial cash/native collateral allocations, contracts, leverage, fees, caps, search mode, ordered fields and grid/config. The published-versus-raw mode must match. Per-window rule validity and tape/Dataset admission still apply independently; identical initial native units need not imply identical gross marked capital across periods. The optional fitted-feature mode appends a separately versioned observation suffix from a published derivative Dataset and a frozen transform. Fit uses available local/global feature values only from the declared actor rows, excludes terminal rows, rejects declared upstream normalization and retrospective cross-asset globals, and pins the source Dataset/artifact, tape and feature config. Later feature views must use the same transform on a distinct strictly later Dataset, without refitting. Masks/staleness are explicit; terminal feature suffix is zero. This verifies the transform scope, not upstream feature causality or data authenticity. No Study/Experiment authority in the observation adapter, new economic protocol or live/unused/final authorization. The optional joint collateral/derivative actor uses the explicit current-row allocation and actual owned-exposure admission below.

`product_accounts/collateral_exposure.py` defines the optional native `OwnedCollateralRiskLimits` (exact nonnegative uniform per-owned-asset, total-owned and combined-gross caps relative to full economic equity). The v4 generic event policy binds these caps independently of v2 affordable-IOC and v3 capacity selection; absent limits preserve all legacy schemas. Full current owned units times marks count even above margin eligibility caps; derivative gross is the sum of absolute marked notionals, with no hedge netting or haircut-based risk discount. All ordinary non-reduce-only fills recheck both any separately supplied derivative limits and the pinned owned/combined caps on tentative post-fill state after the next observed mark and actual execution fees. Hard-risk refusal uses existing native cancellation and consumes neither fee nor capacity; existing affordable-IOC search remains initial-margin-only. `MultiCollateralSession.convert` likewise admits positive purchases only if the native cash/margin check and exact post-conversion risk checks pass. Existing opening allocations may be breached, and marks/funding may breach after admission; v4 event receipts expose post-event full exposure and breaches rather than pretend continuous compliance. Sales, reduce-only and maintenance/forced reductions remain available; this is a local admission rule, not a venue or portfolio-margin model. Standalone low-level conversion is not an event-policy admission API.

`stateful/multi_collateral_allocation.py` provides explicit current-row exact nonnegative target weights (None is HOLD, zero is a request to sell the owned amount) on a v4 pinned cursor with no pending orders. Fix pre-conversion economic equity and current marks for all targets, floor units to caller-declared local lot increments, check inventory lot alignment for requested targets, cap by actual remaining conversion capacity, and bound total executable search lots. Execute sales first, then purchases in canonical asset roster order. A purchase tries the largest affordable/admitted lot quantity down to one using immutable native conversion candidates, respecting available cash, reserved fees, margin, full exposure caps and actual costs. Record unfilled target units and economic refusal codes; no retry consumes capacity or cash. No borrowing, future marks, hidden sale, new ledger or unrequested reallocation; end-row purchases and positive targets with nonpositive equity are refused. Bind opening session/policy, observed row, allocation config/target, actual conversion chain, before/after risk evidence and fixed-original-capital reward; replay checks the exact canonical receipt. This primitive is caller-directed and does not guarantee an exact final target or cure an existing breach. The opt-in joint episode below consumes it without changing the default derivative-only mode. Synthetic tests cover actual-price/fee boundaries, negative equity, residual capacity, published Dataset/tape pins and real PPO with the v4 derivative admission policy. The new risk source owner is included in the exact-source Bundle runtime manifest, requiring original source or refit for older Bundles.

The opt-in joint actor extends MultiCollateralEpisodeConfig with explicit allocation lots/search budget, requiring a v4 policy and lot-aligned actor inventory. The rational nonnegative CollateralAllocationActionGrid in strategies/rl/multi_collateral_actions.py appends owned-asset codes after signed derivative codes; code zero is HOLD, code one is explicit zero-owned target. The episode allocates at the current observed row (sales before purchases, bounded budget clipped in roster order), observes conversion equity endpoints, then projects futures targets on post-conversion equity and sticky drawdown for the next native event. The strict purchase equity floor is peak times one minus the configured drawdown stop; once sticky drawdown reaches the stop, the floor also includes current equity so buys cannot resume. Both pre-purchase and tentative post-purchase equity must exceed the floor. Sales remain possible. The same native capacity and terminal owner are used, and distress during allocation consumes the terminal tail without restarting the actor. Step receipts bind actual allocation, derivative and terminal transitions; reward is their exact sum using the one original capital. Joint observation/context/checkpoint and comparison-plan schemas distinguish allocation grid, lots, full risk caps/gross/breach and purchase floor, with optional frozen fitted features. Legacy derivative-only payloads and code spaces are unchanged. Joint action admission rejects masked and unknown array owners while explicitly snapshots the native CPU integer Tensor-backed ndarray used by SB3.

Existing PPO journal/optimizer/Bundle owners support the extended MultiDiscrete vector, preserving exact native receipt replay and source pins for the allocation and action owners. Independent published later Dataset artifacts and exact environment/source/runtime pins are rechecked after evidence verification, inside the digest-verified private checkpoint copy before model deserialization, after copy/load and after model validation. The same checks apply to read-only admission before and after the private-copy boundary; frozen replay checks the original source/runtime and model pins before and after inference. Incomplete terminal retains inventory/positions/debt and cannot publish a successful fit. The same comparison baseline flattens derivatives and HOLDs owned collateral until the terminal tail, without actor conversions. Study replay assigns current-row actor conversions to the outgoing interval and terminal conversions to the interval ending at their row, reconciling fixed-capital increments once. Grid/config are fixed controls in existing controlled Experiment contracts, not a new permitted factor. Actual raw/fitted joint PPO, comparison, failed fit, tampered journal/source drift and fixed-seed Study tests are mandatory. Local synthetic software evidence only, not venue certification, economic superiority or live authority.

The credit, generic multi-collateral and Hyperliquid partition bundle loaders enforce the same admission boundaries: verify the original training and evaluation environment pins and manifest source/runtime after journal/lineage verification, immediately before checkpoint deserialization inside the verified private copy, and again after copy/load and model validation. Read-only admission rechecks after the private-copy context exits. These are bounded selected-source and environment checks, not hostile in-process tamper detection or pickle sandboxing. Observation projection errors after committed native financial transitions retain typed step receipts and poison the episode until reset; a failed reset has no committed step.

The opt-in strategies/rl/multi_collateral_bundle.py, multi_collateral_bundle_contract.py, multi_collateral_training_journal.py and multi_collateral_replay.py implement a separate raw or fitted-feature PPO artifact contract. Fit one private fresh native Gym on caller-pinned environment and bounded SharedPortfolioPPOConfig, fixed gamma 1, CPU Tanh 64x64 actor/critic, exact actor-step budget and at least one completed settled episode. Reuse the existing ActorFact and OptimizerLineageRecorder/verify_optimizer_lineage for actual forward/rollout/GAE/minibatch/optimizer-state digest joins; no second training algorithm or ledger. Write canonical bounded journal/lineage and manifest with exact member sizes/digests, source/runtime roster and final policy/optimizer state, attach manifest-without-policy binding to the checkpoint and publish once by atomic no-clobber directory rename. Failed or incomplete fit never publishes a bundle. Short journal write poisons the active wrapper. Loading requires an independently trusted expected manifest digest, same training environment, separately pinned evaluation environment strictly later in observed UTC time, matching window-independent semantics/spaces and optional external registered config. Check full member roster, canonical bytes, source/runtime and replay every recorded training action with the same native Gym and optimizer evidence before unsafe SB3 deserialization; only a verified private checkpoint copy is loaded. Read-only admission performs no model deserialization. After load check native model/config/architecture, checkpoint binding and exact final training state; deterministic fresh evaluation checks frozen model/optimizer digest before and after replay, records bounded actions and canonical native receipts, reconciles fixed-capital reward and preserves incomplete endpoints as non-comparable evidence (strict replay rejects). A trusted digest is not a signature or proof of source authenticity, full independent gradient reconstruction, native binary attestation, economic edge or safety of an untrusted pickle. Published mode retains independently verified Dataset/tape identities; the Bundle itself does not fetch or authenticate market data. The real raw and published synthetic bundle cases are required without skip in PPO Runtime CI. The separate evaluation/runs/multi_collateral_published.py owner admits independently pinned published Dataset/tape/policy inputs, builds the native Gym, verifies frozen fit statistics and binds plan, implementation and runtime digests before comparing the frozen candidate with the same initial owned collateral and a flat-derivative actor. Both arms use the same native execution and terminal conversion; the baseline is not assumed to have zero return. Publish canonical write-once result evidence and verify it by complete deterministic replay. An incomplete arm keeps its native receipts but has no comparison delta. Raw and fitted synthetic comparison cases are required without skip. The opt-in evaluation/experiments/multi_collateral_study.py and multi_collateral_study_samples.py extend the same comparison with a fixed registered seed cohort, read-only bundle preflight, single-attempt StudyStore publication and exact native action/receipt replay. Interval rewards include current-row terminal collateral conversions and reconcile to original gross marked capital; paired increments subtract the identical flat-derivative baseline rather than assuming zero cash return. Invalid endpoints suppress cohort aggregation/bootstrap, and irregular event clocks suppress bootstrap. See [product-wallet seed Study](controlled-experiment-loop.md#product-wallet-seed-study). The v2 Study summary additionally binds a feature-independent flat financial path digest over the verified action codes, step receipt digests, terminal state, full event window, reward and equity; the original environment-bound baseline digest is retained. The separate evaluation/experiments/multi_collateral_experiment.py and multi_collateral_experiment_contract.py register bounded controlled variants over replay-verified seed cohorts, preserving the common flat financial baseline and all fixed economic/data/seed controls. Only fitted-feature mode, PPO training budget or training layout may change by the declared factor; exact paired improvement and positive settled candidate equity govern development-only selection. Failure or incomplete endpoints consume budget and suppress selection at freeze; the independent schema always denies final-evaluation authority. See [controlled Experiment and development freeze](controlled-experiment-loop.md#product-wallet-controlled-experiment-and-development-freeze). No independent economic protocol or final/live authorization.

### Opt-in strict spot cash execution

`MarketExecutor` / `SharedPortfolioSession` /
`run_shared_portfolio_replay(..., strict_spot_cash=True)` provide a
cash-only deterministic long-only execution boundary. It requires
`allow_short=False`, `max_leverage <= 1`, full collateral haircut and
no stochastic slippage. The caller declares an all-spot roster; this
does not authenticate venue instrument kind. On each processed row
nonzero due funding and negative non-trade cash flows are refused.
No future dataset tail is inspected for these checks.

The original native `BookState.execute_fill` resolves the actual lot/
no-lot quantity, price, multiplier and fee. Immediately before writing
that same book it rejects a proposed negative cash or exact inventory,
with no separate affordability arithmetic. The stateful processor records
`no_fill` (insufficient_spot_cash or insufficient_spot_inventory), consumes
no liquidity/cost/inventory, and leaves the ordinary IOC/GTC expiry and
retry semantics in charge. Later fills may spend **already executed** sell
proceeds, not projected future sales. Released reservation capacity is not
reallocated within the same bar. This first contract refuses the entire
allocated fill rather than shrinking it to the affordable lot; a separate
decision-mark reserve can improve execution frequency. Existing terminal
settlement orders use the same native path; legacy `liquidate_at_close`
is explicitly refused in this mode. The book is checked at the incoming,
pre-fill and completed interval boundaries.

The executor's new strict policy digest wraps the existing digest; the
default mode and ExecutionCostConfig payloads/identities remain unchanged.
This is an opt-in software boundary, not retrospective economic equivalence,
mixed spot/perp margin accounting, stochastic gap protection at order
submission, or a claim of actual exchange admission. Historical study
receipts and source-bound execution remain unchanged until reviewed cutover.

The optional fill_cash_observer on MarketExecutor, SharedPortfolioSession
and run_shared_portfolio_replay emits a separate native_fill_cash_observation_v1
for each successfully completed stateful execution invocation, including
empty batches. Each ordered row binds the actual OrderEvent identity and
invocation-local sequence, exact quantity before/after, price/multiplier,
actual execution cost, and BookState cash and cumulative cost immediately
before/after execute_fill, before margin handling. The accepted quantity
projection, signed principal and cash/cost transitions must reconcile
exactly; the batch covers every filled/partial_fill event and reconciles
the actual ordered order-fill cost (a costed margin/insolvency forced close
is in the result `interval_cost` but not in this observation). Rejected fills
emit no committed row. The read-only `NativeFillCashRecord.quantity_legs`
view splits the accepted exact contract-quantity delta into signed
`closing` (reducing the prior position) and `opening` (new or additional
exposure) fractions. For example, a position changing from +3 to -2 has
closing -3 and opening -2, not an opening of -5. The two legs sum exactly
to the original signed delta, including sub-float residuals. This does not
create two execution events, split the observed cost, allocate carry or
compute realized PnL; the original fill remains authoritative and its
serialized fields are unchanged.
This is an observation, not a new book or cost allocation. Non-order
delisting/settlement, margin flattening, split, funding, dividend, interest
and other carry are outside the per-fill cash transition. It cannot prove
the minimum cash over all such movements or venue authenticity. An observer
failure aborts the native invocation/replay; previous emitted observations
or external callback side effects are not transactional. Default-disabled
observation leaves execution identities, legacy OrderEvent and ledger
serialization unchanged. It does not change a frozen trend-OOS protocol,
authorize its economic successor, or eliminate the need for an independent
cash/venue oracle.

`PreTradeRisk.constrain` は、有限なtarget/currentからの差分でもL1合計が
float overflowし得るため、requested / ordinary / constrained / emergency
turnoverとproposalからのprojection L1を有限値として検査する。非有限は
risk予算や診断値へ渡さず失敗とする。公開`RiskConstrainedTarget`にも
requested / constrained turnover・projection L1の有限非負とrisk scaleの
[0, 1]を課す。`emergency_flatten_mask`と`reduce_only_mask`は真偽配列だけ
受理し、整数・実数・文字列のtruthinessを暗黙の緊急指示として扱わない。
目標/current、公開risk evidenceの各weight vector、緊急・reduce-only maskと
native/compatibility/stateful/reconciliationのtarget admissionは会計と同じ
private array snapshot guardを使い、mask付き配列や保持されたmasked owner、
入れ子のmasked値を変換前に拒否する。ndarray/memoryviewのnative owner chainを
検査し、終端はNoneまたは既知のnative buffer (bytes/bytearray/array/mmap) に限る。
NumPyのstride-view wrapper等の不透明なownerは属性を呼ばず拒否する。
既知型の判定には型identityを使い、metaclassの等価比較で認可しない。
callerが既に失ったmaskは復元しない。
不正なactor targetはSharedPortfolioSessionを進めず、口座・order・observerを変更しない。
正常域の投影・閾値・理由と、既存研究結果は変更しない。

`BookState.settle_positions` の上場廃止・非アクティブ銘柄の精算maskも、
一次元bool配列のみ受理する。整数・浮動小数点（NaNを含む）・文字列や
二次元maskに加え、欠損フラグを隠したmasked arrayも、清算対象へ
変換せず、口座を変更する前に拒否する。
正しいbool maskの既存の精算金額・保有数量・回復率は維持する。
`BookState` の数量・mark価格・契約倍率および公開会計更新の数値vectorも、
`np.asarray` が欠損maskを捨てて隠れた値を使用しないよう、masked arrayを
正規化前に拒否する。リスト・タプル・`deque`・`UserList`に加えて、
ABC `Sequence`未登録でも`__len__`と`__getitem__`を実装する添字型コンテナ、
およびobject配列に内包されたmasked arrayも同様に拒否する。
入れ子の添字値を検査と同時に一度だけsnapshotへ保存し、NumPyへの変換は
そのsnapshotから行う。原コンテナの二度読みで新たなmasked値を取り込まない。
検査中のコンテナ参照は保持し、動的な子の`id`再利用による検査省略も防ぐ。
循環参照は数値配列へ正規化する前に拒否する。
任意の`__array__`・`__array_interface__`・`__array_struct__`を持つ
不透明なadapterは欠損情報の保持を確認できないため、変換前に拒否する。
配列インターフェースの属性参照が失敗してもValueErrorで閉じる。
また、未検査の独自`__float__`・`__index__`で欠損値を数値化しないよう、
終端のscalarは既存のnative数値・文字列型、Decimal、Fractionおよび
native NumPy scalarに限定する。ndarray subclassのdtypeやtolistの
上書きは信用せず、native dtypeと要素で検査する。
objectを含む構造化配列は拒否する。元のMaskedArrayへの参照が
呼出し前に失われた場合の欠損情報の復元までは保証しない。
通常の数値ndarray・リスト・タプル・`deque`・`UserList`・安定した添字型
数値コンテナの受理は維持する。
特に精算価格・回復率・split・配当・再評価・funding付き
mark-to-marketは、拒否時にcash・保有・費用・履歴を更新しない。
通常の非masked数値vectorと既存の会計・経済意味は変えない。

Stateful `execute_orders` の処理途中で例外が発生した場合、呼出元の
`BookState`と`OrderBookState`は書き換えず、同一`MarketExecutor`の
確率的slippage RNGも呼出開始時へ戻す。これにより同じ注文入力の再試行で
失敗した試行分の乱数が費用へ混入しない。これは**失敗したcallの
決定的再試行**の保証であり、外部side effectや監査observerのtransaction、
同時並行で共有されたexecutorのthread safetyを保証するものではない。
成功したcallの乱数列・fee・order identityは変えない。

Legacy target/強制清算、stateful order fill、recorded-depth paper fillの約定コストは、BookStateを書き換える前に料金計算の浮動小数点表現を検査する。実際に正の金額で約定し費用率が非ゼロなら、unit rateや費用額がunderflowでfloat0になることを無償約定として扱わず、明示的に拒否する。途中または最終値の非有限も費用として計上しない。recorded-depth paper fillでは、非ゼロ数量・価格・契約倍率から計算した約定notional自体が0へunderflowする場合も、料金計算に到達する前に拒否する。一方、約定なし・真のゼロ料率・明示的ゼロmultiplierはゼロ費用として扱い、非対象symbolの不正な中間値が他の有効な約定を壊さない。流動性capacityが正でも、実約定notionalが非ゼロなのにparticipation比がfloat0へ潰れる場合は、legacy target・stateful symbol allocatorの両経路で、非ゼロimpact率と非ゼロcost multiplierの約定を費用ゼロとして続けず、帳簿更新前に明示拒否する。影響額がゼロの設定・no-fillは従来どおり受理し、表現可能な正のsubnormal participationを一律拒否しない。スリッページは従来の乱数列を維持しつつ、非ゼロdrawがfloat0へ潰れたまま課金対象のfillに使われることを拒否する。tail倍率適用で表現可能になる場合だけ計算順を変えて回収する。通常の表現可能な費用・真のゼロ・過去の証拠は再分類しない。このfail-closed境界は真の取引所費用の精度保証や利益証明ではない。

`simulation.native_transition.execute_native_target_transition` owns the shared
one-bar numeric-target → pre-trade-risk → canonical-executor step. It returns
the existing `RiskConstrainedTarget` and `ExecutionResult`; it does not add a
second account or ledger. Replay and PPO callers keep their policy/action state,
pre-execution cached-target rebinding, split handling and evidence capture around
that transition. PPO's historical no-risk shortcut remains unchanged.

Weight-to-quantity sizing uses the current book's mark prices, the same valuation
basis as its equity and weights. An entirely cash book uses the current dataset
mark for its first entry sizing, including `BookState.zero` callers that omitted
initial prices; placeholder book marks must not determine entry units. A nonzero
target weight must produce a finite nonzero target value, unit notional, quantity,
and book-authoritative `quantity * mark_price * contract_multiplier` value; any
overflow or underflow at these stages fails closed instead of silently flattening
the target. A true zero target short-circuits to zero quantity without requiring
`mark_price * contract_multiplier` itself to be representable. Initial
`BookState.from_weights`, stateful target reconciliation, single-symbol replay,
and directional PPO share this sizing authority. This does not mutate the caller's
book. Trading close remains the submission reference
for order identity, limit/stop offsets, and order-completion diagnostics. Distinct
mark and trading prices must not generate a rebalance for an unchanged quantity
proposal. Direct low-level reconciliation callers that omit valuation prices
retain their explicit reference-price sizing contract.

不変条件:

- `BookState.position_values` / `portfolio_value` とstateful bar終了時のfunding前equityは、呼出元のNumPyがunderflowで例外を要求していても、float64で表現可能な非ゼロsubnormalの保有価値を維持する。非ゼロ保有を評価した金額が0へ潰れるか非有限になる場合は、0保有や有限equityへすり替えず明示拒否する。公開mutableな保有配列・cashが後から変更された場合にも、帳簿のread境界で非有限・表現不能を検出する。生成時にfloat64へ正規化されたquantities・mark_prices・contract_multipliersが後から非float64配列へ置換された場合は、整数のsilent wrapや暗黙の演算精度変更を避けるため評価を拒否する。statefulの処理バーのmark配列は配当・現金利息・borrowの書込みに先立って形状・dtype・非ゼロ保有の表現可能性を検証し、不正入力による部分carryを拒否する。funding前equityはBookStateと同じ検証関数で再評価し、fundingの累積値は対応するbook mark-to-marketが成功した後に加算する。statefulのfinish_bar段階では帳簿・累積費用・注文状態を一時状態で計算し、証拠リストの失敗した追記を取り消してから例外を再送する。全処理成功時のみBookStateを同一オブジェクトへ反映し、return履歴の既存部分を毎バー再コピーしない。これはbegin_bar・fill・注文admissionまで含めた全区間トランザクションの保証ではない。契約倍率がNoneへ直接置換された場合はAssertionErrorに依存せずValueErrorで拒否する。成功時のfill・fee・funding・marginの意味と過去artifactは変更しない。
- `BookState.apply_split`はmarkの除算を呼出元のNumPy error modeから独立させ、表現可能な正のsubnormalを保持し、0または非有限になるmark、非ゼロのexact quantityが表示用floatの0に潰れる分割を数量の反映前に拒否する。検証済みの新しいmark配列を置換して反映し、旧mark配列のread-only状態や契約倍率との共有storageに起因する数量だけの部分更新・契約倍率の書換えを防ぐ。通常の分割数量・markの演算順・丸め、保存済み証拠は変更しない。
- 正の有限equityでの`BookState.weights`・`cash_weight`・`gross_exposure`・`net_exposure`・`margin_utilization`は、非有限の比率・集計値を返さずValueErrorで拒否する。呼出元のNumPy error modeに依存せず、表現可能なsubnormalは保持する。netの通常のbinary64集計が非有限になる場合だけ、表現済みweightのexact rational和から有限の相殺結果を回収し、表現不能なら拒否する。正常域の演算順・丸め、非正equityの既存診断値と帳簿は変更しない。
- `BookState.set_margin`は、保存後に呼出元が変更したcash・position・mark・契約倍率について、明示`maintenance_requirement`の有無にかかわらず現在の口座評価をmargin fieldの更新**前に**検証する。不正口座で例外となっても既存の`margin_used`・maintenance・deficit・termination状態を部分変更しない。有限な相殺ポジションと従来のmargin-call境界は維持する。
- order submissionとfillを区別する。 Stateful `execute_orders` は新規・既存active orderの銘柄番号が現在のmarket roster内にあることと、submit indexおよび既存active orderの処理・trigger indexが開始時点までに観測可能であることを、submission event・配列indexing・会計処理より前に検証する。将来のeligible indexを持つ既知の注文は保持できるが、将来のsubmissionやpending stateを持ち込めない。注文作成と単体admissionは銘柄indexと注文のsubmit/eligible/expiry index、単体admissionはprocessing indexもネイティブ`int`として検証する。stateful開始時はstart_index・bars・新規/active注文と明示的なreconciliation取消遷移の前後の銘柄と時刻index・pendingのlast-processed/trigger indexを、pendingの処理時刻検証はprocessing・submit/eligible/expiry・last-processed indexを、比較やindex変換の前に検査する（任意の時刻はnullを許す）。boolや比較を上書きする派生型を拒否し、submit ≤ eligible ≤ expiry（期限なしを除く）を再検証する。単体admissionも負の銘柄indexを拒否する。銘柄roster・注文時刻の不正はstateful開始時に `OrderDomainError`、単体admissionでは `OrderAdmissionError` として扱う（注文domainの検証を共有し、admission境界で変換する）。 `PendingOrder.apply_fill` はeligible index以上かつexpiry index以下（期限なしを含む）の時刻だけを受理し、直接呼出しでもこの時間境界を迂回しない。正当な既存注文のidentity・数量・費用・時刻境界は変えず、明示的な取消遷移の処理時刻も開始時点以前に限定する。過去のterminal archive全体の真正性を証明するものではない。
- 単体admissionは口座・予約projectionの全銘柄の契約倍率が存在し、銘柄数と一致し、有限かつ厳密に正であることを金額演算前に検証する。不正倍率を最小notionalやleverageの経済拒否と混同せず、`OrderAdmissionError`で拒否する。明示`OrderIntent`のadmissionは、量子化後の非ゼロ数量について`abs(quantity) * admission_reference_price * contract_multiplier`（指値の場合は従来のmarketabilityに応じた価格）をBookStateと同じ左結合の浮動小数点演算で評価し、非有限なら既存のpretrade leverage拒否、0へのunderflowなら`unrepresentable_notional`で明示拒否する。下限設定0でも0金額の非ゼロ注文は受け入れず、正のsubnormal金額は保持する。実約定価格での台帳検証も別途維持する。
- stateful admissionの仮想BookStateは約定済みではない注文のrisk reservationであり、現在の処理開始価格で既存保有の非ゼロ評価額がfloat0へ潰れる状態を受理しない。予約数量・現金の更新候補もBookStateと同じ有限・非ゼロ評価額の契約で**更新前に**検査し、失敗時は仮想口座の状態を変更しない。表現可能な正のsubnormal額はNumPy呼出元のunderflowエラーモードに左右されず許可する。
- openでmarketableでないLIMITはminimum-notionalにlimit価格を使う一方、同バーの予約リスクはprocessing-open価格で評価する。limit基準の注文元本が非ゼロでもopen価格での予約保有価値がfloat0へunderflowする場合、eligibleイベントや予約変更の前にunrepresentable_notionalで拒否する。表現可能な正のsubnormal open評価額は受理し、minimum-notionalの価格基準は変えない。
- target reconciliationで既存保有のdecision-reference grossを評価するときも、BookStateと同じbinary64表現契約を適用する。非ゼロpositionのreference valueが0/非有限へ潰れる場合は注文を作る前にfail closedとし、正のsubnormal reference valueは呼出元のNumPy underflow設定に左右されず保持する。
- feeはrealized fillに対して一度だけ計上する。
- spread / impactを複数channelで二重控除しない。
- `interval_net_return` は実約定・全明示cash flow反映後の最終equityを正本とする。`interval_gross_return` は同じ実約定経路について、最終equityへexecution costとborrowを戻し、signed funding・dividend・cash interestを除いて価格損益を分離する。OPENからのasset returnへ事後weightを掛ける近似や、cost-zero条件で戦略を再実行した反実仮想とは扱わない。
- partial fill後のpositionはrealized fill quantityで更新する。
- `fill_ratio` と `unfilled_turnover` は注文の消化状態を表すため、requested側と同じsubmission reference priceでfilled quantityを評価する。adverse/favorableな実約定価格の変化だけで注文残量が消えたように見せない。`filled_turnover` は実際に売買した金額を表すためactual fill notional / starting equityを維持し、このcompletion指標とはprice basisを分ける。 真にrequested notionalが0のidentityケースだけ`fill_ratio=1.0`とし、0より大きい微小要求を固定toleranceで要求なしへ丸めない。未約定なら0、部分約定なら実際の消化率を返す。
- completion evidenceのsubmission-reference notionalは、非ゼロ要求・非ゼロ約定について0/非有限へ潰れることを許さない。要求側が表現不能ならstateful実行開始前に、約定分のreference notionalが表現不能ならBookState更新前にfail closedとし、偽のrequested/fill_ratio証拠を残さない。
- lot数量はdecimal表記をexact rationalへ変換し、承認された整数lot数を保有・注文残量の共通authorityとする。任意の初期端数は保持し、float表示はゼロ方向へ保守的に射影する。float表示値の足し引きで次の残高を作らない。
- 数量のcanonical文字列解析とFractionからfloatへの射影は、入力の意味を変えずに反復計算を省くため、標準型かつサイズ上限内の値だけを保持する2,048-entry LRU cachesを使う。型サブクラスや大きな入力はcacheを迂回し、canonical判定・有限範囲判定・保守的射影は従来どおり実行する。
- per-barのcorporate-action処理は、すべてのsplit factorが厳密に`1.0`のときだけ`BookState.apply_split`を省略する。1.0と異なる係数は、注文cancel閾値より小さい差でも正確に適用し、order-cancellation toleranceは従来どおり注文をcancelするかの判定だけに使う。
- signed fillのcash移動は承認された数量のfloat射影・価格・contract multiplierから求め、feeを一度だけ引く。clone、split、settlementはexact残高を引き継ぐ。明示的なabsolute target指定だけはexact旧残高との差額を会計してから新残高へ置換する。 BookStateの約定で変更されるexact残高は、非ゼロなのに保守的なfloat射影が0となる場合はcash・inventory・費用・実行counterを変更する前に拒否する。真の残高0と表現可能な非ゼロ端数、および復元済みで当該約定が変更しない既存exact dustは維持する。
- capacityによる部分約定は、元注文の整数lot上限内で、実際のfloat約定金額がcapacity以下となる最大lot数を探索する。逆算の割り算誤差で1 lotを失わず、quantity/capacity上限へ丸め許容幅を加えない。
- liquidityの数量・流動性枠の裁定は、requested notionalが正しく表現できる場合でも、native quantity capacityで切った非ゼロ約定の`abs(fill_quantity) * actual_fill_price * contract_multiplier`が0へunderflowするなら`unrepresentable_notional`の明示的なno-fillを返す。約定数量・capacity・exact inventoryを消費せず、有限で正のsubnormal notionalは有効とする。BookStateの非ゼロ約定金額検証も残す。
- PendingOrderはcanonical rational文字列の累積約定数量を保存し、JSON再読込後も残量を再現する。旧float-only payloadは記録済み値として読めるが、過去に失われた精度を回復したとは扱わない。最小発注額や真のsub-lot rejectionは緩和しない。

Explicit `OrderIntent.reduce_only=True` supports MARKET orders only. Admission
rejects absent, same-direction or insufficient actual exact inventory, independently
of hypothetical pending fills in the economic projection. When the solvent
processing-open book is already above the gross leverage cap, an otherwise valid
MARKET reduce-only close may be admitted only if it lowers gross exposure. Such
recovery closes reserve their exact accepted inventory during the admission pass
and do not reduce projected exposure before a fill, so an unfilled recovery close
cannot authorize a duplicate close or later opening. Both over-cap and under-cap
admission conservatively reserve gross exposure: an unfilled closing order
never releases leverage headroom for a subsequent opening. Sequential opening
orders still reserve their proposed gross exposure, while an otherwise feasible
same-bar rotation may be rejected until the close has actually filled.
Allocation then checks the actual priority sequence and caps each
closing fill at the opposite inventory remaining. Exhausted active remainders
expire explicitly; true sub-lot inventory stays visible. Fees and capacity apply
only to actual accepted lots. Without an explicit source profile, minimum notional
and all existing constraints still apply. A legacy zero-target MARKET request is
represented internally as a reduce-only exact-inventory close, but this does not
waive its minimum-notional or other execution constraints. Without an explicit
reduce-only roster, a same-side smaller MARKET target is also represented as
reduce-only only when actual holdings at decision reference prices exceed
`maximum_gross`. This inference does not apply to LIMIT/STOP orders or when a
roster is explicit, including an empty roster. The omitted-roster legacy
zero-target behavior remains unchanged; an explicit roster controls whether its
symbols' zero targets are reduce-only.

The optional `MarketOrderProfile` binds verified Dataset identity/full symbol order,
selected source rules, raw source hash/retrieval, one-way USD-M assumption and the
strict `reduce_only_exits` flag into execution-policy identity, including rule stress.
Only the Binance raw-source builder/loader constructs supported immutable profiles;
artifact loading requires an external digest and rederives all fields from saved
duplicate-free raw JSON. Selected contract multipliers must be one. Current filters
applied to historical bars are an explicit current-snapshot assumption, not historical
filter reconstruction or a verified account configuration.

Selected MARKET orders intersect dataset, runtime and source lot grids by exact
decimal LCM. Stress intersects this common grid with its scaled grid; rule-burden
diagnostics report the actual stressed/nominal common-grid ratio. Admission and
allocation enforce source min/max quantity, including capacity-clipped fills; an
over-maximum request is rejected, not split. Ordinary notional retains the maximum
dataset/runtime/source floor. With the flag enabled, actual same-side reductions or
zero targets create reduce-only orders and waive declared venue notional only;
the explicit runtime floor still receives notional stress. Reversals and unselected
symbols retain ordinary minima. False provides a matched ordinary-order profile.
Across target reconciliation, an equal outstanding residual is reused only when
its Dataset identity, execution-policy identity, reduce-only flag, order type,
time-in-force and explicit expiry index all match the current request. A stale
or incompatible order is cancelled and replaced before admission rather than
being reused only to fail later with `identity_mismatch` or an outdated lifetime.
For an otherwise identical persistent order, the original eligibility index
is retained so repeated decisions do not restart the latency clock.
Exact closing deltas still project conservatively to float requests. A
capacity-sufficient no-lot reduce-only fill consumes the exact inventory when its
request covers the projected position; lot- or capacity-limited fills retain their
exact remainder. No dust is written off.
Selected non-MARKET orders and the compatibility `liquidate_at_close` shortcut fail
closed in profile mode; use explicit stateful orders. Side permissions, funding,
costs and margin keep their existing owners. The profile is not a complete live
exchange-filter emulator or a strategy qualification.

Shared-cash directional evaluation accepts this optional profile through the
common replay/executor path. Explicit-profile results use
`directional_market_profile_arm_v1`, bind the evaluated policy/profile identity,
and retain exact terminal quantities. Every current arm result, including the
omitted-profile `directional_arm_v1` schema, requires exact zeros from the
account's exact quantities for terminal flatness. Previously saved results are
not rewritten; their recorded terminal fields continue to describe their
original evaluation. Strategy factories, costs, hard risk and training are not
altered by passing a profile.

Stateful execution rechecks exact inventory immediately before each closing fill:
margin handling after a previous fill can invalidate precomputed allocations.
An exhausted or newly insufficient position expires the closing remainder without
a fill. Other orders retain their original capacity reservations; any released
capacity stays unused. Events and final capacity evidence count actual fills only.

The flag is strictly boolean and true changes the order ID. Intent and event
readers accept legacy mappings without the field as false. Their explicit
`canonical_payload()` omits false to preserve default payloads; generic dataclass
serialization includes the new false field and is not byte-identical to old
mappings. Restoring an intent recomputes its identity, so changing or stripping a
true flag without changing the ID fails. Pending partials preserve the flag.
- 金額は既存のfloat契約を維持し、allocationとcashで同じ約定数量の射影・価格・multiplierの乗算順を使う。OrderEvent v1はfloat数量のままで、極端な非表現可能lot積のlossless ledgerとは主張しない。
- 極端な三因子の金額計算で途中の `quantity * execution_price` がfloat overflowする場合、括弧を変えれば数学的な元本が有限でも、実際の約定と `BookState` のcash・評価額は左結合の同一float算術を権威とする。未約定のrequested notional診断だけは有限になる乗算順を採用できるが、capacity判定と約定金額は演算順を揃えて安全側に拒否する。部分約定の8 ULPの調整上限も維持し、会計が表現不能な約定を成立させない。
- `MarketDataset.quantity_notional`、`notional_to_quantity`、`market_notional` は、有限で非ゼロの入力から途中または最終のfloat演算で数量・金額が0へunderflowする表現不能な変換も拒否する。`CONTRACTS`出来高のquote notionalは `raw_volume * reference_price * contract_multiplier` の左結合で評価し、演算順の付け替えで途中のoverflow / underflowを隠さない。真のゼロ数量・ゼロnotional・ゼロ出来高は0を許し、非アクティブsymbolの表現不能なunit priceが他symbolの有効な換算を妨げない。
- minimum-notionalのadmission価格はそのbarで決定可能なLIMIT実行価格に合わせる。LIMITがprocessing openですでにmarketableならopen価格を使い、まだmarketableでなくbar内touch待ちなら `limit_price` を使う。したがってfavorable gapで実際にopen約定できるorderをlimit値だけで誤rejectせず、逆にopen約定のactual notionalがminimum未満なのにlimit値だけで誤admitしない。MARKET / STOP_MARKETの既存reference-price admission、projected leverageのreference-price評価、fill-time allocationのactual execution-price再確認は変更しない。
- `ExecutionRuleStress` が有効な場合、tick / lot / minimum-notional / adverse tick-roundingの変更は `MarketExecutor.execution_policy_digest` へbindする。nominal/default stressは既存cost digestをそのまま維持する。これによりnominal policyで作られたworking residualをstressed executorが同一policyとして再利用しない。
- effective `tick_size > 0` のとき、外部/manual LIMITの `limit_price` と STOP_MARKETの `stop_price` はそのpoint-in-time tick grid上でなければadmissionでfail closedする。floatへの射影で生じる数ULPの表現誤差だけは同一grid点として扱い、実質的なoff-tick boundを後段のexecution-price roundingで別価格へ自動変換しない。一方、canonical target reconciliationがoffsetから内部生成するLIMIT/STOP boundは、未来のeligible-bar ruleを先読みせずsubmit時点のeffective tickだけを使って保守的にgridへsnapする（LIMIT buyは切り下げ/sellは切り上げ、STOP buyは切り上げ/sellは切り下げ）。eligible時点でruleが変わっていれば通常admissionが再検証する。`tick_size == 0` は従来どおりprice grid未指定として扱う。
- maker/taker cost分類はorder typeだけでなくrealized liquidity roleに合わせる。LIMITがそのprocessing barで初めてeligibleになり、同じbarのopenで既にmarketableなら、そのfillはliquidity-takingとしてtaker feeとfull spreadを使う。新規LIMITがbar内touchまでrestする場合、および以前のeligible barからcarryされていたLIMITが後続bar openでcrossする場合はresting orderとしてmaker feeとhalf spreadを使う。MARKET / STOP_MARKETは従来どおりtakerである。この分類はfill価格・数量・capacityを変更しない。
- fundingは対象時刻・符号・quantityに対して一度だけ計上する。
- funding・borrow・dividend・cash interestの各carry cash flowでは、非ゼロの取引・rate・時間の積がfloat0または非有限になる場合はcash/ledgerを更新する前に明示拒否する。実行順は従来のleft-associated binary64積とfunding/dividendのdot集約を維持し、複数銘柄間の正当な符号相殺による合計ゼロと、rate・year fraction・保有量・cashの真のゼロ効果を許す。strict NumPyでも表現可能なsubnormal保有と合法なcarryを維持し、表現不能な金額をゼロcash flowとして見過ごさない。borrowは零の時間・倍率で短絡し、非ゼロ寄与が潰れた場合はcash/borrow_cost反映前に拒否する。これは成功時の会計意味を維持するソフトウェア境界であり、過去の経済証拠を再計算・再分類しない。
- borrow、mark-to-market、liquidationを別channelで追跡する。session calendarでclose-to-close間隔がnominal barより長い場合、closed-session gap分のcash interest / borrowはnext-open fill前のbookへ、processing bar分はfill後のbookへ適用する。continuous cadenceではこの分割は発生せず、従来の1-bar elapsed carryと等価である。
- terminal mark-to-marketとforced closeを混同しない。旧互換の `MarketExecutor.liquidate_at_close` は標準stateful執行経路ではなく、profile modeでは引き続き拒否する。強制market closeは元の設定がLIMITでもtaker feeとfull spreadを適用し、最小発注額・参加上限によって保有が残れば清算完了としない。元の未決済notionalを消化率に残し、off-grid旧保有量も、実際の約定notionalがcapacityを超えない量だけをlot gridへ進める。 split後の正確な既存数量は、未約定のsymbolで表示用floatへ置き換えずに保持する（`BookState.execute`のopt-in `preserve_unchanged_exact=True`、通常の明示absolute targetの従来挙動は変更しない）。これらは既存の研究protocolや結果を再分類しない。
- maintenance marginはbar closeだけでなく、(1) 各processing barのopen（全fill前、gap有無に依らない）、(2) fill後bookのintrabar adverse extreme、(3) close mark・funding後の3点で検査する（`MarketExecutor._update_margin` / `_check_intrabar_margin`）。(2)はconservative bar-path順序と同じく、net longはlow、net shortはhighで評価する（collateral haircutがmaintenance rate未満の病的設定では、銘柄ごとにsurplusを最小化する側のextreme）。shared cross-margin口座のmaintenance surplusは銘柄価格について分離可能かつ線形なので、観測[low, high] boxでの同時最悪値は**全ポジションが同時にそれぞれのadverse extremeにある組合せ**であり、これを採用する（単独では割れないが同時には割れる組合せも清算する）。isolatedは単一銘柄のみなので同じ判定になる。fill後holdingsを評価するため、bar内で既に減らした数量は減少後で評価し、bar内のfill時刻とextremeの前後関係は別途モデル化しない。
- breach時の強制清算価格: openでのbreach（gap）はopen、intrabar breachはadverse extreme、closeのみのbreach（funding・borrow・markによる）はmark price。OHLCは清算engineがbreach priceをどれだけ越えて約定したかを示さないため、intrabarは計算上のbreach priceではなく観測extremeを保守的な約定価格とする。乖離するvenueのliquidation tier・insurance fund・ADLは未モデルである。adverse extremeでのequityが非正ならINSOLVENCY、それ以外はMARGIN_CALL。最初のtermination reasonを保持し、後続のmaintenance検査でINSOLVENCYをMARGIN_CALLへ上書きしない。
- 強制清算（margin call・insolvency・retained terminationのflatten）はfreeではない。`_flatten_after_termination` は既存のfill cost model（`_fill_cost_vector`: fee_rate、taker fee、full spread、`impact_rate * sqrt(participation)`、slippage）でtaker market closeとして課金し、tick roundingは通常fillと同じ（adverse tick-rounding stress時は決済側に不利な方向）。lot・minimum notional・participation上限では制限せず全量を閉じる。impactのparticipationは通常stateful fillと同じcausal capacity reference（既定は直前の完成bar）を使い、quote/native poolの大きい方、正のcapacityがないpoolはunit participationとする。`floor_zero`は残る非負equityを超えて課金しない（cashは0で止まり、未払い分は`total_cost`に計上しない）。`retain_debt`は全額を債務に残す。清算費用は`total_cost`・`interval_cost`・`cost_by_symbol`に含めるがorder eventではなく、`NativeFillCashObservation.interval_cost`は注文fill費用だけを保持する。close後の清算はそのbarの`returns_history`を清算後equityで更新する。
- 研究reset（2026-11-28 owner判断）に従い互換modeは設けない。以前のsimulatorはintrabar breachを見逃し、強制清算を無費用にしていたため、short/leverage口座（legacy executor・`allow_short=True`既定の`PPOTradingEnv`・native linear carry）のmargin call頻度、清算後equity、`retain_debt`の債務額は保守側へ変わる。long-only・非leverage・cash非負のspot口座（strict spot・native spot）はadverse lowでもcollateralがmaintenanceを下回らず、挙動は変わらない。保存済みevidence・runは再計算・再分類しない。
- OHLCVだけからqueue positionやhidden liquidityを再現したとは主張しない。

`MarketExecutor` の標準executionはnext-openであり、decision row `t` の注文は最初にrow `t+1` のopenで約定可能になる。participation capacityのvolume authorityは `ExecutionCostConfig.processing_bar_volume_capacity` に明示bindする。

- `False` が**default**のcausal modeであり、processing barの直前に完全終了したbarのvolumeをcapacity poolへ使う。base-volumeをmarket notionalへ換算するときも、その前barのcloseをreference priceに使う。直前barが未観測（`information_available=False`、遅延公開・欠損等）または存在しない場合はcapacityを0とし、他barへfallbackしない。銘柄別に参照し、他銘柄の未公開volumeを計算に入れない。current processing barの最終volumeはcapacityへ使わない。native fixed / calendar-month / strict spot cash経路とcarry・directional経路は従来からこのmodeを要求する。candidate runの`zero_overlay_dataset_fields_authoritative` overlayは従来same-bar defaultを暗黙に継承していたが、同じく因果modeへ変更し、`zero_overlay_dataset_fields_authoritative_previous_completed_bar_capacity` overlayと実行上同一になる（overlay名は別のrun identityとして残る）。
- `True` は明示opt-inのsame-bar modeであり、processing bar全体のvolumeをcapacity poolへ使う。同一barのopen時点ではbar最終volumeは未確定なので、これはpoint-in-time liquidity forecastではなく軽度のlook-aheadである。2026-11-28まではこのmodeがdefaultだったが、研究resetに伴い互換modeを残さずdefaultを`False`へ変更した。default `ExecutionCostConfig()` / `ExecutionCostConfig.zero()` のexecution-policy digestと学習config digestは変わる（digest計算式は不変で、明示`True`は従来のdigestを再現する）。保存済みrun・evidenceは再分類しない。
- volume unitもcapacity authorityの一部である。QUOTE_NOTIONALは既存のquote-notional poolだけを使う。BASE_ASSETとCONTRACTSは既存reference-price quote-notional poolに加えて、raw base quantity / raw contract countから導くnative quantity poolも同じparticipation limitで拘束し、actual fill priceがreferenceより低いだけでsource volume以上のquantityを生成しない。BASE_ASSETの注文quantity換算は `raw base volume / contract_multiplier`、CONTRACTSはraw countをそのまま使う。trigger-segmentのavailable-volume fractionはquote/native両poolへ同じ割合で適用する。terminal dustの仮想決済も同じcapacity authorityを使い、open segmentで両上限を満たす残存数量だけを評価し、impactはquote/native participationの大きい方を使う。
- どちらのmodeも同じspread / impact / fee / accounting経路を使い、mode差だけで別のexecution-policy digestになる。`False` は将来volumeの予測モデルではなく、同一bar最終volumeへの依存を除くための保守的な既定値である。

- 事後のシミュレーション約定参加率は `trade_rl.evaluation.robustness.fill_participation.audit_fill_participation` で別途監査できる。同一dataset・期間の別口座のshared-cash ledger（portfolio replayの場合は `result.ledger_evidence.intervals`）を入力とし、processing rowと銘柄ごとに注文fill/partial fill（通常のterminal settlementを含む）の絶対数量・notionalを集約する。反対売買を相殺せず、目標weight差分や最低取引金額による除外を使わない。QUOTE_NOTIONALはfill notional、BASE_ASSETはfill数量×contract multiplier、CONTRACTSはfill数量を分子とし、同じprocessing rowの観測済みraw volumeで割る。未観測・ゼロ出来高は不明（合格ではない）、閾値超過は丸め前の十進射影で判定する。空のfill集合は観測範囲内でのみ自明に成立する。経済的terminationの強制清算はorder event外なので、terminated/incomplete ledgerを拒否する。このobserverは口座の独立性・ledgerの真正性・市場実約定を証明せず、既定のcausal capacity、risk、執行、研究gateを変更しない。

Candidate runのexecution overlayがzeroでも、datasetに含まれるpoint-in-time fee/spread等までzeroになるわけではない。既存execution fieldはcanonical executorを通る。

## Explicit insolvency valuation mode (software-only)

The canonical `MarketExecutor` defaults to `insolvency_valuation="floor_zero"`.
This is the existing production/replay/PPO behavior: a terminated account is
flattened by a costed taker forced close with nonnegative cash (the charge is
capped at the remaining nonnegative equity) and the historical execution-policy digest is
unchanged. An explicitly configured `"retain_debt"` alternative is reserved
for result-blind synthetic conformance of historical native-account research.
It keeps a negative cash balance after forced insolvency, including the full forced-close cost, and rejects a new
execution call when its incoming `BookState` is already insolvent, including a
positive-equity margin call, before accepting orders or accruing gap carry.
Within a call, it terminates processing at the first economic termination,
cancels remaining active orders, and prevents any later fill or carry accrual.
The raw `BookState.portfolio_value` is the financial loss authority in this mode.
Its simple-return and drawdown diagnostics preserve the same signed loss:
`interval_net_return` and terminal `returns_history` may fall below `-1.0`, and
`BookState.max_drawdown` may exceed `1.0`. The logarithmic return is different:
log wealth is undefined once terminal wealth is nonpositive, so
`interval_log_return` deliberately keeps the legacy finite lower-bound diagnostic
instead of fabricating a logarithm of negative equity.

The retained-debt choice is bound to order/execution identity by wrapping the
resolved normal execution-policy digest with `insolvency_execution_policy_v2`.
The digest also binds `loss_metric_semantics=unbounded_simple_return_drawdown_v1`,
so the earlier bounded-metric retain-debt prototype cannot share order identity
with this corrected contract.
The default mode keeps the original digest; mismatched order identities are
rejected before executing fills. Changing the option is not an innocuous
accounting presentation change. In particular, a frozen R3 protocol, its source
HEAD, and an old receipt must never be relabeled as if produced by a new HEAD.

The scalar `interval_net_return` is therefore an uncapped simple return in
`retain_debt`; only `interval_log_return` keeps the legacy finite lower bound at
nonpositive wealth. Debt-tail comparisons must still inspect book equity/cash,
the unbounded drawdown/simple-return evidence, and a separate independent account
oracle rather than treating the bounded log diagnostic as financial authority.
Both direct drawdown refresh and mark/funding updates validate the projected
peak and drawdown before committing either diagnostic. An unrepresentable
retained-debt ratio is rejected rather than stored as infinite drawdown.
The legacy denominator floor and bounded-loss mode are unchanged. Public
BookState valuation arrays must retain positive marks and contract multipliers,
including flat symbols.

Retained debt is not a complete venue bankruptcy/liquidation model and is not enabled
by default in shared-portfolio sessions or Gym. Green synthetic tests do
not supply G0–G4 approval, historical market funding or account-rule
calibration, unused data evidence, or live order authorization.

## Independent per-symbol evaluation

同じfrozen model/policyを共有しつつ、strategy/controller wrapperは各銘柄ごとにfresh instanceを生成して独立Replayする。前の銘柄で更新されたwrapper内部状態を次の銘柄へ持ち越さない。

```text
universal frozen model/policy
  ├─ fresh wrapper → symbol A independent replay
  ├─ fresh wrapper → symbol B independent replay
  └─ ...
```

Aggregate P&Lだけを成功判定の正本にしない。ある銘柄の利益で別銘柄の損失を隠さず、各symbol × strategyについてreturns、drawdown、turnover、execution cost、funding、borrow、trade/fill/rebalance diagnostics、terminationを保持する。

共通のwalk-forward OOS stitching API (`stitch_oos`) は、明示されたfold `elapsed_years` を合計し、durationがないfoldは `len(values) / periods_per_year` のdefault clockを加える。独立fold間のgapは別に記録し、returnやdurationを補わない。全foldがdefault clockなら stitched `elapsed_years` は未設定のまま保つ。

`compare_shared_cash_strategy_factories` は、順序付きの各strategy armを一つのshared-cash accountで全Dataset銘柄に適用する比較APIである。armごとに各symbol用のfresh strategy adapterを作り、frozen model objectの共有は許すが、adapter instanceはarm間・symbol間で共有しない。全adapterの検証後、armごとに同じDataset、range、capital、gross budget、execution cost、risk、market-order profile、minimum hold、terminal settlement設定で既存shared-cash replayを一度実行し、各replayのreturnsとexecution diagnosticsからmetricsを作る。gross budgetは既存replayどおりsymbolごとのintent sizingへ適用され、その後portfolio hard-risk projectionを受ける。shared initial capitalはarmごとに一口座であり、銘柄数倍にはしない。fitting、ranking、selectionは行わない。

`evaluation/runs/ridge_artifact_comparison.py` は、同じ仕組みを使う限定的なfilesystem比較入口である。公開済みDatasetのpaired loaderと、呼出し側が期待digest・typed bindingを渡したfrozen Ridge artifactを一度ずつ読み、Dataset identity / schema / artifact digest / ordered feature names、Ridgeのselected featuresとfit-symbol mapping、decision開始時刻に対するfit cutoffをreplay前に照合する。`cash`、`legacy_hysteresis`、`position_aware_zero_cost`、`position_aware_cost` の4 armへ同じ明示的なcapital・risk・execution・range設定を渡し、既存shared-cash replayのterminal settlementとledger evidenceを返す。返り値は使用した正確なvalidated configを保持する。legacyからzero-costへの差はcontroller semanticsも含むbundleで、zero-costから正costへの差がposition-aware経路上のcost proxyを変える。proxyはexecution feeを帳簿へ加算せず、既存ledgerがexecution economicsを一度だけ計上する。このAPIはmodelをfitせず、winnerを選ばず、result artifactをpublishしない。artifact bindingは宣言されたfit contextを固定するもので、過去のfit手順を独立証明するものではない。

The comparator can opt in to forecast-versus-zero diagnostics. It calls the same frozen Ridge model's `predict` with the model's ordered feature indices and scores log-return labels only when the model features and decision-time starting close are available, and the exact horizon endpoint is strictly before the requested stop timestamp while the target close is available by that scoring-as-of timestamp. Forecast and zero-baseline errors use identical pairs; candidate, eligible, and per-reason exclusion counts are retained. The opt-in result uses comparison artifact v2; default calls continue to publish v1. Hourly horizon labels overlap, so pair counts are not independent market samples or significance evidence. This diagnostic is out-of-sample relative to the bound fit cutoff, but supplied predictions are not prequential vintages and the metric is not a P&L or causal-alpha claim.

`evaluation/runs/ridge_comparison_artifact.py` は、その返り値を一つのcanonical `comparison.json` へwrite-onceで保存し、外部digest必須のloaderで完全な4 arm・ledger・config・Dataset/model境界・caller-supplied provenanceを検証する。returnsはproducerが返す`BASE_BAR`、`elapsed_years=None`、全arm共通の正の`periods_per_year`に固定する。flatでorder/capacity eventがない区間は、cash/equity変化を記録済みのcash interest/dividendへ結び、funding boundary合計をinterval fundingへ照合する。cash armはintent・quantityともFLATで、order/capacity、execution cost、funding amount、borrow、dividend、turnoverを持たず、trade/rebalance、closed/open-position、realized net/gross P&Lのdiagnosticsもゼロでなければならない。正負どちらの明示cash interestも保持できる。interval-end returnsから再計算したdrawdownとledgerのintrainterval maximum drawdownは別の測定値であり、前者が後者を超えないことだけを確認する。ledger v2は一部のdelisting/split settlement proceedsを独立fieldに記録しないため、全armに対するuniversal fill-to-cash再構築は行わない。profileは保存された宣言データとして扱い、verifiedな実行profileを復元しない。publisherは渡されたprovenanceを検証するだけで、replay前後のsource/runtime採取、Dataset cadenceの再認証、fitの独立証明は行わない。これは保存・再読込のsoftware capabilityであり、Study protocol、比較結果の採否、G0-G3やprofitability evidenceを追加しない。

`evaluation/runs/ridge_comparison_attempt.py` は上記比較を一回のwrite-once attemptとして実行する薄いfilesystem wrapperである。typed入力とcallerが宣言するresearch-context digestを検証した後、attempt rootを排他予約し、supplied path・binding・configの開始記録を残す。既存provenance ownerを比較の前後で呼び、実際のimplementation/runtime/contextが変化しない場合だけ既存result publisherを一度呼び、strict loaderで再読込してからcompletionを記録する。失敗時はfailure recordを残し、比較が返った後のpublication失敗では利用可能なarm ledger mappingsをpartial evidenceとして保存する。比較呼出しが返る前の内部partial ledgerはpublic APIから取得できない。root単位のwrite-onceはlocal attempt reservationであり、global retry budgetではない。context digestはcaller declarationで、approvalやauthorizationの証明ではない。このsoftware boundaryはfit・data retrieval・winner selection・research approvalを行わない。

### Trading-bot tuning and holdout reporting

`evaluation/bot.py` はshared-cash replayへ既存のnon-zero `ExecutionCostConfig()` を渡す。zero-cost replayは呼び出し側が明示的に指定した場合だけ使う。Hyperparameter selectionは時系列の先行windowだけを使い、baselineと選定candidateのperformance reportは後続holdout windowのfresh replayから作る。`tune_all_strategies` の順位もholdout returnではなく同じtuning window上のobjective scoreに従う。

Bot CLIの`--signal-feature`はDatasetの一意なfeature名を実行前に解決し、対応する`signal_index`をbaseline、cash、全candidate、全walk-forward foldへ固定する。未指定時は従来の0列目を維持する。公開tuning/comparison APIも同じindexを明示でき、boolean・負値・非整数・source Dataset範囲外のindexはchannel追加やreplay前に拒否する。configのindexとDataset identityがfeature semanticsをbindする。channel戦略とconstant/cash controlは従来どおり各自の入力・intent契約を使い、この指定でchannel定義やcontrolを変更しない。

上限付きparameter searchは各parameter axisをまたぐdeterministic sampleを使い、grid先頭のprefixだけに偏らない。`BotReport` のreturn interval数、positive rate、profit factorはbar interval単位のmetricsであり、closed-trade metricsとは呼ばない。Sharpe annualizationはreturn seriesのperiod metadataを使う。legacy integer-clockの `periods_per_year` はpositive integerとし、booleanやfloat frequencyは拒否する。native fixed clockの `MarketDataset` はexecution clockに一致するexact `Fraction` を要求し、`ReturnSeries` は正の有限なbinary64表現を持つnonintegral `Fraction` を別契約で受理する（elapsed_yearsとの混在不可）。legacy nominal integerとelapsed_yearsの構築時検証を維持し、共通performance / paired / seed robustnessはそれらから導出した実効年率時計がbinary64で有限・正であることを計算前に要求する。累積wealth・return、分散、ratio等のoverflowで非有限な成功結果を発行しない。正当な既存の積・統計式・年率許容差は変更しない。`--mode compare` は全期間のin-sample diagnostic rankingであり、holdout selectionではない。baseline P&Lがほぼzeroの場合、relative improvement percentageはundefinedとして報告する。

CLIは既存の `--dataset` directoryまたは明示的な `--demo` のどちらかを要求する。省略時や明示されたpathが存在しない・directoryでない場合は入力errorとして終了し、optimize/compareをsynthetic demo dataへ暗黙にフォールバックしない。

単一strategyのtuning resultは、parameter selection後の後続window reportを返す。一方、`tune_all_strategies` は五つのfamilyそれぞれの後続window reportを表示するため、familyを選ぶ目的で比較した時点でそのwindowはdevelopment evidenceになる。出力の `report_scope=development_family_comparison` はこの意味を示す。family選択後にfinal out-of-sample claimを行うには、さらに後の未閲覧windowで再評価する。

Candidateの選定適格性はtuning-window shared ledger maximum drawdownが20%以下であることを要求する。20%はselection vetoであり、pre-trade stopやholdoutのrealized drawdownを20%以内に保証しない。価格gap、約定損、terminal settlementで観測drawdownが20%を超える場合があるため、holdout drawdownはそのまま報告する。

`balanced` は符号付きのtotal return / max(drawdown, 0.1%)へinterval profit-factor bonusを掛ける。損失の符号を反転せず、損失candidateをcashや正returnより高く評価しない。この比率は年率換算Calmarではない。tuning candidateは終端のexact quantityが全て0、active order remainderなし、economic terminationなしであることも必要とする。Bot reportはmarked equity/P&Lと`terminal_settled`、残余quantity、active order、termination reasonを同時に保持する。決済不能の後続reportはそのまま表示し、利益や決済完了へ書き換えない。ledger evidenceを伴わず手動作成されたreportの`terminal_settled`は`None`とし、未確認の決済を真として扱わない。

各tuning prefixでは既存baselineとparameter gridに加え、同じcapital・cost・windowのcash replayを必ず比較する。cashはgrid budgetを消費しない独立controlであり、同点ならcashを優先する。cashの実損益を使い、cash interestが存在するDatasetをzero returnへ書き換えない。zero-P&L cashのSharpe objective scoreは0とする。後続windowの損益は選定に使わず、正のprefixから選んだ取引candidateが後続で損失になっても、その結果をcashへ差し替えない。requested familyは`TuningResult.strategy_name`、実際に選んだfamilyは`optimized_config.strategy_name` / `optimized_report.strategy_name`で区別する。取引候補が全て不適格でも、cashの実replayが適格ならcashを返す。cashを含む全候補が不適格なら成功を捏造せずerrorにする。

Bot reportはbookの`total_execution_cost`、符号付き`funding_pnl`、`borrow_cost`、`turnover_total`、`fill_count`、`rebalance_events`も保持する。cost/funding/borrowはaccount currency、turnoverは各fill notional / interval開始equityの和であり、ドル額やclosed-trade countとは呼ばない。診断値はP&Lへ再加算・再課金せず、execution/accounting ownerの実測値を報告する。手動で作る従来の`BotReport`では未提供の診断値を`None`とし、未計測を0へ偽装しない。

`walk_forward_tune` / `--mode walk-forward` は同じ探索・score・eligibilityを使い、直前foldで選定して次foldをfresh capital / strategy stateでreplayする。各windowの`report_scope`も`development_walk_forward`とする。`profitable_windows`にはmarked P&Lが正で、かつ終端決済が確認されたreportだけを数える。最後のfoldには割り切れない残余barを含め、隣接するevaluation intervalは重複しない。最後のmarkは次windowの開始markにもなる。後のtuningで既に評価したfoldを再利用するため、全体は`development_walk_forward`であり、独立標本やsealed final evidenceではない。各windowは同じinitial capitalへresetし、`cumulative_return_pct`は正規化returnの仮想積である。capacityやorder sizingを再投資capitalでreplayしたcontinuous wealth pathを表さない。

Botのchannel戦略は`channel_entry_upper/lower`、`channel_exit_upper/lower`をfeature名で解決し、不足時はreplay前にrejectする。閾値ではなく正規channelの符号を使う。synthetic demoはEMA signalと既存のprior-candle channel builderを使い、現在足をchannel extremaへ含めない。adaptive botのregime判定は設定signalの絶対値を使うmomentum判定であり、独立したrealized volatilityの推定ではない。

`AdaptiveProfitConfig`はfinite・nonnegativeなthresholdと、nonnegative integerのfeature index / max holdingを要求し、booleanも拒否する。entryはpositiveで対応exitより大きいことを要求する。zero regime thresholdによるtrend固定と、zero protective thresholdによるexit無効化は明示的な有効設定として維持する。NaNでprotective comparisonを黙って無効にする設定はreplay前に拒否する。

### Direct decision-value study contract

`trade_rl.evaluation.decision_value_dev_study` は、事前固定された直接的意思決定価値学習（Direct Decision-Value Learning）の研究契約と、現行の合成データ診断の実行境界を定義する。**旧TD8 protocol v2（実データ）は履歴閲覧・検証の対象であり、現行runnerからの再実行は禁止する。** 新しいsolver・model schema・paired projection・proposalで古い研究認可ダイジェストを使い回すことはできない。

- **現行TD8 software-only gate（protocol v4）**: `run_decision_value_dev_study` は `DecisionValueStudyPlan(data_scope="synthetic_only")` と `real_scope_authorization_digest=None` を要求し、`artifact_root` の公開済みCanonical Datasetをmanifest/配列/ID/artifact digest照合で検証する。`identity_payload_json` の `synthetic_only: true` は発行元の申告にすぎず、データの合成由来や独立認可を暗号学的に証明しない。実行時は凍結した3学習器・4シナリオとの一致を検査し、既存出力dirを事前拒否。出力は `decision_value_dev_study_protocol_v4_software` / `decision_value_dev_study_result_v4_software` で、正常診断は `SOFTWARE_ONLY`、原因判明した不正は `INVALID / BLOCKED` とし、収益性・新規G4/G5/liveの証拠として扱わない。独立した研究審査と新しい研究認可が成立するまで、旧Tier D実データの新sourceでの再実行経路を設けない。

- **Source scope契約**: `DecisionValueStudyPlan` の型は、従来の `"synthetic_only"` と履歴用 `"real_development"` を識別し、後者にSHA-256設定ダイジェストを要求する。ただし、設定ダイジェストは独立研究認可ではない。**現行`run_decision_value_dev_study`は`"real_development"`を一律に拒否する。** scope不一致・旧実データの無断再実行はfail-closedとなる。
- **旧実データ仕様のダイジェスト（認可そのものではない）**: `compute_real_scope_authorization_digest` により、Dataset ID、期待artifact digest、銘柄、初期資本、horizon、候補行動、コスト率、リスク制約、ブロック定義、Ridge設定および既消費開示文言を含む仕様のSHA-256を再計算し、旧プロトコルのフィールドと照合する。呼び出し元でも作成できるハッシュであり、外部G0–G3承認・新sourceへの実行許可は含まない。
- **TD8 software v4のidentityと学習証拠**: 新しいsynthetic-only protocol/result schema v4は、完全な`ExecutionCostConfig.execution_policy_payload()`と`PreTradeRiskConfig`の全フィールドをhashへ束縛し、既存real-development v2 digestは不変に保ちながら未宣言のexecution/risk差分をv2では拒否する。各eligible sampleにはprefix B0教師のfit cutoff/normalizer/model/source-runtime digest、study protocol、全risk、資本、horizon、候補一覧、両分岐の資産・費用・ledger digestを含むv2 evidenceを付与し、blockのlabel-evidence rootを成功resultへ保存する。value-modelのreference digestも、このrootと旧recipe digestの組でbindする。TD8の同一stateに全非HOLD候補が揃わない場合やhorizon不一致の場合に加え、Dataset/時刻だけが一致しても観測特徴・口座・未約定注文・riskを含むpre-intervention snapshot全体が候補間で異なる場合は、v4 batch作成時および全TD8 value-headのfit前に拒否する。v1モデルや保存済み結果の意味は変更しない。
- **時系列ブロック構造**: 各ブロック（`DecisionValueBlockSpec`）は `train_start < train_stop < fit_cutoff < eval_start < eval_stop` の厳格な時系列順序を要求し、過去情報のみで学習（B0 Ridge、B1 線形価値、B1c 保守的線形価値、B2 浅層非線形価値）を行い、評価区間をreplayする。
- **保守的意思決定価値モデルと不確実性割引 (B1c)**: `ConservativeLinearDecisionValueModel`（`schema_version="conservative_linear_decision_value_v2"`）は、候補行動ごとの回帰係数ベクトルに加え、重なり群の平均多重度 $\bar{m}_k = \frac{1}{N_k} \sum_i m_i$ と有効自由度 $\text{dof}_k = \max(1.0, N_k / \bar{m}_k - p_{\text{eff}})$ に基づく残差共分散行列 `covariance_matrices`、不確実性ペナルティ重み `uncertainty_penalty_weight`、および片道切替コスト `one_way_switch_cost` を保持する。標準化特徴空間でのRidge回帰係数および共分散行列は、元座標系 $x$ へのアフィン変換行列 $A$ により $w = A^\top \beta$、$Cov(w) = A^\top Cov(\beta) A$ として代数的に折りたたまれ、モデルのシリアル表現および推論コードとの完全な互換性を維持する。ポリシー `ConservativeLinearDecisionValuePolicy` は、予測標準誤差 $se = \sqrt{x^\top \Sigma_k x}$ を用いた下側信頼限界（LCB: `mean - lambda * se - c * extra_turnover`）により不確実性と切替ターンオーバーを保守的に割り引く。
- **B1c有効自由度（実装との対応）**: 現行実装の残差分散は、重なり相関行列 $\Omega$ と射影 $H$ から $\text{dof}_k = \max(1,\ \mathrm{tr}[(I-H)\Omega(I-H)])$ を用い、`fit_conservative_linear_decision_value(residual_dof_out=...)` で候補headごとに取り出せる。`overlap_groups` は区間が接する（`decision_time == 直前のterminal`）branchを同一groupに連結する開示用の数であり、自由度には使わない。非重複ラベル（branch step = horizon）では $\Omega$ は単位行列に近づき、dofは標本数からパラメータ数を引いた値に近い。
- **TD7旧v1とTD8の後方互換境界**: TD8の新モデルartifactにはB1 `synthetic_linear_decision_value_v2`、B1c `conservative_linear_decision_value_v3`、B2 `synthetic_shallow_decision_value_v2`を用い、旧B1 v1/B1c v2/B2 v1を新solverの結果で偽装しない。学習済みv1モデル・古いpaired介入・旧プロトコルの意味を、TD8改修の効果で暗黙に書き換えない。v1は元来の切片にもRidge penaltyを掛けるsolver、旧B1/B1c/B2のHOLD・FLAT選択/score、pendingを除いたv1予測と実pending口座へのproposal、旧v1 paired action codecを維持する。TD8のみ別途version指定したsolver、hold-relative推論、native proposal、paired介入を使用する。異なるversionで実行した研究を旧実験の再現と呼ばず、新しいコードの結果で凍結済みTD7数値を書き換えない。
- **旧B1/B1c/B2とBLAS互換性の検証境界**: 旧B1/B1c/B2の既存artifactは保存済みSHA-256で検証し続け、旧B2 v1のcanonical JSONはTD8専用の入力正規化フィールドを持たない。BLASの違いによる新規fitの係数・共分散の最終bit差を想定し、新規fitの互換テストでは元mainの全係数配列を厳格な数値誤差で比較し、同一計算環境で旧Ridgeの正規方程式を独立に検算する。旧B1/B1cの係数・共分散も元mainから採取した完全な数値goldenと厳格な許容差で比較する。旧B1/B1c/B2の保存形式そのものは係数固定モデルのcanonical JSON/SHA-256でバイト単位比較する。異なる計算環境で新たに学習したモデルのSHA-256一致までは保証しない。
- **TD8補正設計（protocol v2, `decision_value_dev_study_protocol_v2` / `decision_value_dev_study_result_v2` / `decision_value_real_scope_authorization_v2`）**: TD5-TD7の直接価値学習は、(i) 全学習状態がflat（`_HoldQuantityPolicy`参照を`start_index=t`で起動）で、ラベルが実質「tでエントリーし24バー保有して清算」であり、口座ウェイト係数が恒等的に0だった、(ii) 判断に閾値が`1e-12`しかなくノイズでchurnした、(iii) 非定常な`funding_bps`が後続ブロックで線形外挿された、という3点が診断で確認された。TD8はこれを結果前に固定した次のパラメータで補正する（変更は新protocol versionと新authorization digestを要求する）。
  - **到達可能状態ラベル** (`evaluation/decision_value_reachable_labels.py`): branch時刻 $t$（`train_step`=horizon=24でラベル窓は重ならない）ごとに、`start_index = max(train_start, t - label_prefix_bars)`（`label_prefix_bars=48`）から平坦な初期口座でB0 cost-aware policyを走らせ、$t$で候補行動を1回だけ介入し（baselineはexact-quantity HOLD）、以後B0が $t+24$ まで継続して終端で強制清算する。ラベルは候補とHOLDのネイティブ終端equity差 / 初期資本である。これは「到達可能状態」の**切り詰めprefix近似**であり、$t$時点の口座は48バーのprefixの長さとB0がflat開始であることに依存する。全候補（all-FLAT、損失・ゼロを含む）を保持し、設定済み決済に至らないpairは`ineligible_pairs`として計数して黙って落とさない。現行software-only v3は、各非適格pairについて`decision_value_ineligible_pair_v1`の監査レコード（baseline/candidateの終端評価額・cash・正確な保有数量・費用・funding・停止理由・insolvency・未約定残・観測区間数）を`ineligible_pair_outcomes`に保持して結果JSONへ加える。学習用の有効なlabelには変換せず、値を0と捏造しない。ただし全pairが非適格で学習可能なlabelが一つもない場合は、現行runnerはfit前に例外停止するため結果JSONの永続化は保証しない。
  - **B0参照の因果的再fit**: `RidgeForecastStrategy`は`fit_cutoff`より前の意思決定を拒否するため、block-levelのB0（`fit_cutoff`=ブロックfit cutoff）はtrain window内で動作できない。`causal_b0_reference_provider`は同一recipe（特徴index・horizon・alpha・entry/exit閾値）を各branchのprefix開始時刻 `fit_cutoff = timestamps[start]` で再fitし、prefix開始前に`reference_min_fit_bars=96`バー未満しかないbranchは参照なしとしてスキップ・計数する。評価アームのB0は従来どおりブロックfit cutoffでfitする。参照が評価アームのB0と同一modelでない点は既知の限界である。
  - **HOLD相対action rule**: `LinearDecisionValuePolicy` / `ConservativeLinearDecisionValuePolicy` / `ShallowDecisionValuePolicy` は `hold_relative=True` で、$Q(s,\text{HOLD})=0$ の構造的ゼロ、全候補（FLAT含む）を学習headとして扱い、`select_hold_relative_action` が $\max_a(\hat\Delta_a - m_a)$ が厳密に正（かつ`1e-12`超）のときだけ行動し、同点はHOLDとする。ここで $m_a = k \cdot 2c_{\text{eval}}\sum_i |w^{(a)}_i|$（`round_trip_cost_fraction`、$w^{(a)}$ は候補の目標ウェイト、HOLD対象は現行有効ウェイト）。HOLDと同一のネイティブproposalになる候補はno-opとして無視する。ストレスcost補正は `(c_eval - c_train) * (Σ|t-e| + Σ|t| - Σ|e|)` のみで、訓練costと等しければ0である（旧flat起点の`compute_posture_cost_adjustment`は`hold_relative=False`の既定でのみ残る）。
  - **事前固定のmargin選択** (`evaluation/decision_value_margin.py`): 倍率 $k \in \{0, 0.5, 1, 2\}$ をtrain window内だけで選ぶ。成熟したbranchラベルを時間順に前半75%（fit）と後半25%（calibration）に分け、fitで一時モデルを学習し、calibration区間（fit最終ラベルのmaturityの後ろに1バーのembargo）でネイティブ口座のclosed-loop replayを各 $k$ について実行して**費用控除後net return**が最大の $k$ を採る。厳密な同点は大きい $k$。評価block・fit cutoff以降のデータは一切使わない。B1/B1c/B2に同じ手順を適用し、選択結果・各 $k$ のreturnをartifactに記録する。
  - **入力特徴の一様変換** (`evaluation/decision_value_feature_transform.py`): 全アーム（B0を含む）の入力を、train windowの(symbol, feature)ごとの平均・標準偏差で標準化し $[-3, 3]$ にclipする。統計はtrain windowだけから計算し、`normalization_digest`へ変換digestを束縛する。`funding_bps`を含め特徴は削除しない。`covariate_shift_report`は評価区間のtrain基準z（平均・最大絶対値・clip率）を診断として出力するが何も自動除外しない。clip規則は診断で`funding_bps`のシフトを観測した**後**に選ばれた事実を研究上の自由度として開示する。
  - **事後prior撤回**: `unexcited_prior_std`の既定をmain相当の無情報値`1.0`へ戻し、TD7再実行で導入した`1e-3`の事後調整は撤回する。protocol fieldとして凍結し、authorization digestに束縛する。
- **姿勢認識プロポーザルと未約定注文保全 (TD7)**: `preserve_posture_aware_proposal` は、`LinearDecisionValuePolicy`、`ConservativeLinearDecisionValuePolicy`、`ShallowDecisionValuePolicy`、および `_FixedEntryPolicy` に共通する統一的な姿勢保全セマンティクスを提供する。(1) レイテンシ下（`latency_1bar`, `latency_2bar`）で未約定注文が進行中の場合、目標ウェイトを実効ウェイト $w_{\text{eff}} = w_{\text{account}} + w_{\text{pending}}$ に一致させつつ `hold_current_quantity_symbols` への追加を避けることで、`reconcile_target` による進行中注文の早期キャンセルを防止して約定を保護する。(2) 約定完了後は `hold_current_quantity_symbols` に追加して毎時の微小ドリフトによるリバランスターンオーバーを完全に抑止する。(3) 損失ポジションを保有中に全候補の方向スコアが非正となった場合、自動的に現金化（`ACTION_FLAT`）を選択して損失の拡大を防止する。
- **因果性プローブと台帳突合**: 各ブロックの評価開始直前に、未来データ（t+1以降）の価格・volume・feature・fundingを無作為摂動し、activeな将来tradable maskと将来available_atのon-time/delayedを反転し、information_availableも整合させたデータセット上での意思決定が元データセットと完全一致することを確認する因果性プローブ（Causality Perturbation Probe）を実行する。protocol v2ではfit cutoff以降を摂動したデータで特徴変換・B0・ラベル収集・全head・margin選択のパイプライン全体を再実行し、係数SHA-256・B1c共分散・選択margin・評価開始時の意思決定が不変であることを要求する。また、各ブロックの全アーム・全シナリオについて、台帳の注文・約定・資産推移・手数料・終端清算が整合していることを検証する（Ledger Evidence Reconciliation）。
- **現行TD8の教師vintage（合成software-only）**: B0教師を歴史上のprefix開始で再fitする場合、ブロック全体の将来の統計量を流用しない。raw Datasetから `train_start` 以上 `prefix_start` 未満で、かつ `prefix_start` 時点に利用可能な記録だけを使った標準化・clipのvintageを作り、fitとprefix/continuation判断の双方へ渡す。学習器の事後的なblock訓練変換と教師vintageは意図的に分ける。教師の参考方策digestをv3へ更新し、historical TD8 protocol v2・旧2024Q1研究結果は再計算/再分類しない。
- **TD8のprefix別教師・paired evidence（software-only）**: `ReferenceVintage`は参照B0の実際のprefix開始、model fit cutoff、normalizer digest、係数/設定からのmodel digest、Dataset ID、コードとruntime manifestのdigestを保存する。同じblock内の異なるprefixを共通recipe digestだけで同一教師と扱わない。各eligible labelにはこの教師vintage、baseline/candidate両側のnative終端値・損益・残数量・ledger digest、介入前native prefix digestを結び、`eligible_pair_outcomes`としてblockの`result.json`へ保存する。v4の各receiptにも`native_prefix_digest`を明示保存し、batchで`prefix_identity_digest`を教師vintage・source ID・介入位置と共に再計算する。全候補を一斉に改変して各receiptを再ハッシュした場合も、記録済みprefix identityとの不一致を拒否する。digestや教師identityの入替え、元labelとnative結果の不整合は学習前に拒否する。ineligible/terminated pairも教師vintageを残し、成功sampleに変換しない。これらはcompact evidenceであり、全native interval ledger本文は含めないため、後日のdigest検証には同じsource/runtimeでの再現/原ledgerの保全が別途必要である。ここでのprovenanceは外部データの真正性やG4を証明しない。旧TD7モデルや2024Q1履歴は再fit・再分類しない。
- **TD8のfit・校正での時間境界（修正版software-only）**: ブロック最終B0/B1/B1c/B2の共通変換は`train_start..train_stop`のうちblock `fit_cutoff`時点までに到着した値だけから標準化統計を作り、学習・評価で同じ変換を利用する。margin選定の75%一時fitは**別の**`fit_cutoff`時点までのraw sourceから統計をfitし、元labelの意思決定特徴をそのvintageで再encodeする。残り25%のcalibration特徴を一時fit統計に含めず、校正replayも一時fit時点の凍結normalizerで行う。marginの校正replayは全候補でnative source-backed ledger oracleの整合を要求する。学習器の最終block-wide変換を校正時点へ再利用しない。
- **TD8の比較不能pairと失敗attempt**: insolvent/risk termination・終端の残建玉/未約定等によりpairが比較不能な場合、baseline/candidate両側の終端資産・途中までの変化・終了理由・残数量・未約定残を候補/時刻に紐づけて保持する。対象blockの一時fit・最終fitはfail-closedとし、比較可能なsurvivorだけを自動採用しない。指定`output_dir`には成功resultではなく`incomplete-pairs.json`（`INVALID / BLOCKED`）をwrite-onceで保存する。このreceiptは`decision_value_incomplete_pair_attempt_v3`（writerが出力する現行schema。既にdisk上にある`decision_value_incomplete_pair_attempt_v2`はreaderが引き続き受理する）で、dataset ID・frozen protocol digest・公開artifact digest・package sourceのcontent digestとruntime manifestのcontent digest（`build_candidate_run_provenance`のimplementation/runtime digest。作業ディレクトリのpathには依存しないが、束縛するのはそれらの内容だけで、checkoutの真正性や実行環境そのものの同一性は証明しない）、block ID、全ineligible pairの`decision_value_ineligible_pair_v1`記録（両側の評価額・現金・正確な数量・費用/資金調達・insolvency/終了理由・未約定・区間完全性）、pairs digestとreceipt self digestを持つcanonical JSONである。`fit_admitted=false`・`retry_policy=write_once_no_restart`を固定し、同じrootへの再試行は実行前（`FileExistsError`）にも書込み時にも拒否し、無効endpointをlabelへ再分類しない。`load_incomplete_pair_attempt`は、root内容がこの1ファイルのみであること、canonical bytes、field集合、self/pairs digest、pair件数、全pairの`admissible_for_fit=false`を厳格に検証し、書込み時に返る`IncompletePairedLabelsError.receipt_digest`を`expected_receipt_digest`として渡せば再封印された改ざんも拒否する。`output_dir`未指定のときはreceiptを作らず中断する。中断条件は「全候補がineligible」ではなく**1件でもineligible pairがあるblock**であり、部分的に比較可能な（一部eligibleの）blockでも、`output_dir`指定時は従来の中断に加えてreceiptを書き、そのrootを再利用不能にする（以前は何も書かれなかった）。失敗した位置は`phase`（`training`=主fit / `causality_probe`=摂動データでの再実行）でdigestに結び、`causality_probe`ではreceiptに摂動後viewの`observed_view_digest`を記録する（`training`では`null`）。v3の`observed_view_digest`は`dataset_id`・symbols・feature名・global feature名と、`timestamps`・`features`・`global_features`・`open`/`high`/`low`/`close`/`volume`・`funding_rate`・`tradable`・`feature_available`の各配列（名前・dtype・shapeつき）を対象とするcontent digestであり、`fee_rate`・`mark_price`・`available_at`等のoptional配列や`identity_payload_json`は含まない。したがって任意の完全なsource identityではなく、その範囲のviewだけを識別する（v2の同digestは`open`/`high`/`low`/`close`/`volume`/`funding_rate`/`features`のみが対象だった）。同じ1つのroot・同じreceiptが使われ、どちらの位置でも1回のみ作られる。implementation/runtime identityは実行開始前に一度だけ解決し、中断経路での再計算失敗がreceiptを失わせない。`load_incomplete_pair_attempt`は各pair recordの構造（必須field・型・有限な数値文字列・`admissible_for_fit=false`）も既定で検証し、ピンなしでも不正な再封印内容を拒否する。**writerとreaderは同一のvalidator**（`_validate_incomplete_pair_record`）を共有する。writerはrootをclaimする**前**に、組み立てたreceiptをreaderと同じ`_decode_incomplete_receipt`で検証し、したがって**writerが生成するreceiptは構造・canonical・digest検証を通る**（readerでの再読込は次の資源budgetも満たす必要がある）（rootを確保したのに再読込できない、あるいはcanonical encodeの例外でrootが再試行可能なまま残る、という状態を作らない）。readerは入力receipt全体を既定64MiB以下で有界に読み、read前後のregular fileメタデータ変化も拒否する。64MiBを超える従来の正当なreceiptは任意のrootで常に読めるとは主張せず、trustedな外部receipt digestをpinして`max_receipt_bytes`を明示指定した場合のみ最大512MiBまで許可する（これはschemaの絶対サイズではなくreaderの資源budgetである）。外部receipt digestをpinしたreaderとwriterの自己検査は、canonical v2/v3のrootにあるreceipt_digest memberを除いた生bytesのSHA-256を、JSON深度・構造走査やdecodeより前に照合する。canonical rootではこのmemberがpairsより後にあり、後続fieldはscalarだけなので最後のliteral markerを候補として扱い、memoryviewで追加の全体copyを避ける。これは必要条件の早期拒否であり、digest一致時も全従来validator・canonical bytes・pairs/self digest・pin照合を必須とする。未pinの経路、既存形式・byte budget・経済判断は変えず、信頼済みpin自体の真正性や正当な巨大入力のaggregate資源上限は保証しない。数値文字列はFraction前に有界な文法（ASCIIの符号付き10進/科学表記または`分子/分母`、最大16,384文字、仮数・分子・分母は各4,000桁以下、指数絶対値4,096以下）で検査し、`1e99999999`や巨大文字列のような入力は定数時間で拒否する（v2・v3共通のreader規則）。整数fieldは64bit範囲に限る。非有限・表現不能なendpoint値（`nan`/`inf`/`-inf`の文字列やfloat、文法境界外の文字列、範囲外の整数remainder）は、v3ではその位置に`nonfinite:nan`/`nonfinite:inf`/`nonfinite:-inf`/`nonfinite:oversized`/`nonfinite:unparseable`という定義済み文字列sentinelとして記録され、validatorはv3に限りそれを受理する（v2では受理しない）。有限値は検証後そのまま保存する。sentinelに置換できない構造的に壊れたrecord（欠落field・型不正・範囲外のindex/action・直列化不能な値）は、構造をplaceholderにした最小のvalid pair（`admissible_for_fit=false`、`reason_codes`先頭が`receipt:unvalidated_source_record`、全endpointがplaceholder）にquarantineされ、元recordは上限65,536文字のtext・truncate状態・元text全体のSHA-256・検証エラーとして`unvalidated_source_record`に保存される。切り詰めなしならreaderは格納textのUTF-8 SHA-256を独立再計算して検証する。切り詰めがある場合は格納prefixがちょうど上限長であることのみ検査でき、欠落末尾を含むSHA-256はreceipt単体から再計算できないため、外部pinか元sourceとの照合なしに原記録の完全性を主張しない。placeholderは実際の会計端点ではない。encodeの意味検証またはstrict self-checkで証拠不正が見つかった場合だけ全pairをquarantineして再検証する。いずれもendpointを成功labelへ再分類せず、証拠をsilentに落とさない。writerはcanonical部品をprivate temporary spoolへ順次書き出し、自己所有のspoolのみread-only mmapして既存のstrict decoderで再検証する。producerの正規化済みtreeはdecode前に解放し、全receiptのheap bytes結合を避ける。検証後は1MiB単位のcopyで完成済みstage fileを作る。外部readerは従来のbounded bytes readを維持し、untrusted fileをmmapしない。spoolの書込み・flush・mmap失敗（ValueError等を含む）、短い書込み、source encode/strict decodeでのMemoryError・OSErrorは証拠の意味不正と区別し、quarantineへ再分類せず伝播する。成功receiptは公開しない。rootが未公開でも経済retryを認可しない。spoolとstageの一時disk使用・file-backed RSS・decoded tree・単一pairの資源は残り、総量/CPUの絶対上限ではない。writerは完成済みのreceiptだけを含むprivate sibling directoryを作り、共有の`atomic_rename_directory`によるOS強制のno-replace renameで一括公開する。空のrootを先に公開してhard-linkする方式は使わない。競合する空directory・既存receipt・symlinkを上書きしない。通常の公開境界ではrootは不存在または完成済みであり、rename後は同じrootへのrestartを拒否する。公開前のプロセス中断ではprivate stageが残り得るが、未公開stageは成功結果や経済実行許可ではない。公開後のmodeはprivate stageを継承する。電源断への永続性、任意のparent/stage差替えに対する原子的保護、aggregate byte/node上限は保証しない。残るファイルI/Oなど環境起因の失敗を成功扱いしない。all-FLAT候補の0件を根拠なくゼロ係数/ゼロ共分散に代入しない。部分観測終端値はsettled return・成功labelとして扱わない。
- **TD8失敗receiptのJSON事前深度制限（software-only）**: 共通v2/v3 writer/reader検証はcanonical JSONのデコードと再エンコードより先に、raw bytesの引用符・バックスラッシュescapeを考慮した定数状態の深度走査を行い、object/arrayのネストが32階層を超える入力を拒否する。さらにcanonical receiptのrootが`{`で始まらないraw bytesをJSONデコード前に拒否し、巨大な非object配列がdecoder内で展開されることを防ぐ。 top-levelの`pairs`配列内の直接要素がobject以外の場合、入れ子や文字列内の同名キーに惑わされずJSON decode前に拒否する。直接pair objectの未知field名・escape付きfield名・schema最長キーを超える名前・重複field名と、必須field（`_PAIR_KEYS`）の欠落もdecode前に拒否し、合法な`reference_vintage`等の入れ子field名にはこの制約を適用しない。top-levelの未知root field名（schema内の最長名以下でも）・`pairs`を含む全ての直接root member名の重複・escape付きroot member名（Unicode escapeによる別表記も含む）は、canonical v2/v3 writerの出力に存在しないためdecode前に拒否する。現行schemaの最長field名を超えるroot keyも、巨大な名前文字列をコピーせずdecode前に拒否する。非canonicalな空白は後段の従来どおりのcanonical bytes検査で拒否する。直接rootとpairのスカラーfieldを配列・objectに偽装した入力と、配列ではない`pairs`はJSON decoder前に拒否し、大規模container展開を抑止する。また、直接pairのobject field（`baseline`・`candidate`・`reference_vintage`・`unvalidated_source_record`）にarrayまたは非`null`のscalar、array field（`candidate_action`・`reason_codes`）にobjectまたは非`null`のscalarを偽装した入力もdecode前に拒否する。`null`のような値は既存のfield重複・欠落の診断順序を保ち、後段の厳密な型validatorで拒否する。直接pairのscalar-only配列（`candidate_action`・`reason_codes`）は、要素にarray/objectを含む場合もdecode前に拒否する。文字列内の引用符・区切り文字や、入れ子を許す`reference_vintage`にはこの制約を適用しない。事前検査で許容したprimitive値・その他の入れ子構造の厳密な型検査は既存validatorに残す。このpreflightは既定で合法なv2/v3の件数・文字列長を新たに制限しない。読込APIの任意引数`expected_max_ineligible_pairs`に、別途検証した凍結blockとcandidate rosterから導出した**正のnative整数**の上限を渡す場合のみ、直接pair object数の超過を`json.loads`より前に拒否する。単一blockの上限は`(1 + (train_stop_index - train_start_index) // train_step) * (len(candidate_actions) - 1)`で、teacher不在の時刻は実件数を減らしうる。receipt単体の`protocol_digest`からこの上限を復元・認証することはできず、既定は`None`のまま、既存v2/v3の検証・受理条件、writer出力、digest、過去のINVALID/BLOCKED判定を変更しない。上限指定はaggregateなヒープ/CPUの絶対保証や研究認可にはならない。通常の構文・canonical bytes・pairs/self digestと`INVALID / BLOCKED`判定は従来のvalidatorを正本とする。既存の`reference_vintage`最大16階層とfile readerの64MiB（外部digest pin付き最大512MiB）上限は維持する。さらに読込APIの任意引数`expected_max_json_nodes`は、外部で検証したsource/receipt profileから導出する正のnative整数を受理し、JSON value nodeの総数をdecode前に制限する（counting contract v1: rootを1、objectの各member valueを重複出現も含め1、arrayの各要素を1と数える。container自身もvalueであり、key名・文字列内の文字はnodeに含めない）。深度走査に区切り文字の計数を追加し、同じ引用符・escape状態と最大32階層のstackで処理する。正当なJSONに対する値ノード数の制限であり、構文やcanonical/schema/digest検証を代替しない。既定Noneは従来の走査とv2/v3受理条件を維持し、writer出力・digest・既存失敗証拠を変更しない。この任意reader envelopeは総byte/pair budgetと併用できるが、producer側の超過時の証拠保持・ヒープ/CPUの絶対保証は未実装であり、Issue #1134のaggregate/producer課題は未完了である。 canonical bytesの照合とpairs/self digest計算は外側のobject・pairs配列を分割し、既存canonical encoderによる各pairのbytesを順次比較・hashする。writerも同じ分割結果を連結するため、v2/v3のcanonical表現やdigestは変えず、配列全体の再encodeに伴う追加bufferを抑える。raw bytes、JSON decoded tree、最終writer出力、単一pairのencodeは依然としてメモリに保持され得るため、総メモリ・CPUの絶対上限を保証しない。 外部で検証済みのpair上限が指定されたreaderと自分のpair件数を把握しているwriterの自己検査は、事前構造走査で得た各pairのbyte spanを利用し、root（pairsを空配列へ置換）と各pairを個別に標準UTF-8 JSON decoderへ渡す。厳密な配列区切りと再構成全体のcanonical bytes・pairs/self digest・全pair validatorを維持する。明示上限を伴う64MiB超の入力で完全なpair layoutを得られない場合は全体decodeにfallbackしない。外部pair上限未指定の従来readerは従来のdecode経路を保持する。全raw bytesとdecoded tree、単一pair・root scalarのallocationは残るため、任意の512MiB入力に対する絶対的な資源保証やschema変更ではない。
- **TD8 failure-receipt rootの同時差替え拒否（#1134、software-only）**: 既存の64MiB既定／外部digest pin付き最大512MiB・strict v2/v3 JSON／INVALID-BLOCKED・write-once契約は維持する。POSIXのreaderは既存rootの全ancestorをno-followのdirectory FDで固定し、そのFDを起点に読み取り用のdirectory FDを開いて`os.scandir(fd)`で単一entryを検査する。パス名で列挙し直さず、検査・readの間にrootのpath identity（device/inode）とroot FD基準のreceipt leaf inodeが実際に開いたfile FDと一致することを読込前後に要求する。rootを別の**正規directory**へrenameで差し替えた場合も、単にsymlinkを拒否するだけでなくJSON decode前にfail-closedとする。単一entry検査前・検査直後・file read/close後にrootのdevice/inodeとmtime/ctimeを比較し、同一directory内のentry追加・削除などの観測されたinventory変更もdecode前に拒否する。atimeは通常の読み取りで変化するため比較対象外。portable fallbackもroot metadata fenceを追加するがdescriptor-relative identity保護はなく、非POSIXの同時差替えをatomicに防ぐとは主張しない。POSIXでも悪意ある同一inodeの外部変更やABA全般の不存在、許可された512MiB本文のpeak RSS/CPU、producer aggregate byte/node cap、後方互換の全規模receiptサイズは未実証で、Issue #1134は継続する。
- **現行TD8のsource-backed会計診断**: `evaluation/decision_value_ledger_oracle.py` の区間照合を教師ラベルのbaseline/candidate両分岐（ラベル採用前）と評価全アームに適用する。 未約定イベントも含む全注文のsource ID・execution digest・処理時刻を先に照合してから、注文イベントの約定数量と執行価格から現金・保有数量を再計算し、執行価格にはraw OHLC ± 1tickの必要条件（厳密なlimit/stop約定検証ではない）を課し、各区間の売買回転率とbar markから観測可能な最大DD下限を独立再構築する。これらの反例を検出した上で、Canonical Marketのmark価格と契約乗数で各バーの評価額・期間収益率を復元する。途中のコスト・資金調達・借株・配当・現金利息はobserver記録額を利用し、それらの**料率・経済価格を独立再計算するものではない**。このoracleは株式分割等のcorporate actionを再現せず、split_factor!=1では合格させない。最終BookStateとの一致だけで「独立会計全面検証済み」と主張しない。
- **Write-once出力**: 現行 `run_decision_value_dev_study` は既存出力dirをfit前に拒否し、成功時に `protocol.json`、`result.json`、`summary.md` を作成する。最終書込直前にも既存dirを拒否するが、3ファイルを原子的に一括保存する仕組みは備えていないため、途中例外時の部分出力がないことまで保証しない。

## Artifact and evidence rules

- Canonical JSON/digestのauthorityは `trade_rl.artifacts` に置く。 共通の `atomic_write_bytes` は同一parentの排他的stage作成・file flush/fsync・atomic replace・directory sync（Windowsを除く）を行う。stageの排他的作成に失敗した場合やreplace成功後はstage名をunlinkしない。replace後のdirectory sync失敗は公開済みの可能性があるエラーで、元targetの保持を保証しない。信頼されたparentを前提とし、悪意あるparent/stage差替えや電源断に対する完全な保護は別契約。
- Market dataset artifactのcodec/publicationは `trade_rl.data.artifacts` が持つ。
- Candidate/evaluation runはimmutable filesystem artifactとして残す。
- Candidate Run、Study EvidenceSet、canonical market datasetのdirectory publicationはstagingから**OS側で既存先の置換を禁止するatomic rename**で行う。Linuxは`renameat2(RENAME_NOREPLACE)`、macOSは`renamex_np(RENAME_EXCL)`、Windowsは既存先を拒否するrenameを使う。未対応のOS/ファイルシステムではfail-closedとし、チェック後に空ディレクトリが作られても置き換えない。Windowsで一時的なdirectory lockによるpermission errorが出た場合は有界retryし、sourceの消失やdestinationの出現を検知したら失敗する。部分copyや通常POSIX renameへ切り替えない。
- Candidate Runはresolved result `summary.json`、raw interval return `returns.npz`、implementation/runtime/research-context evidence `provenance.json` の3ファイルを一体としてpublishする。
- Candidate Runは実行前後でimplementation/runtime provenanceが一致する場合だけpublishする。実行中にsource/runtime provenanceが変化したRunを正当なevidenceとして残さない。
- Candidate artifact identityはNPZのZIP圧縮表現そのものではなく、summary/provenanceと検証済みreturn arrayのsemantic contentへbindする。一方、各fileのraw SHA-256/sizeもtamper検出用evidenceとして保持できる。 NPZの物理member rosterはsummaryの各return keyに対応する正確な `<key>.npy` の一対一集合であり、重複member、拡張子の別名、余分なmember、bare NPYを拒否する。実数のinteger/unsigned/float、有限な一次元配列だけを受理し、正常な既存配列のdtype/bytesとsemantic digestは維持する。複素数やtimedeltaを収益率へ暗黙変換しない。 すべてのNPY memberについて配列生成前にheader長を10,000 bytes以下に制限し、一次元の非負整数shape・実数dtypeのitemsizeから計算したdata bytesとZIPが宣言する非圧縮member長の一致を要求する。余分な末尾bytesや切断された配列を受理しない。 結果schema v6–v10についてはsummaryで検証した各strategyの実period数（shared-cashはexpected_periods）と全memberのNPY shapeも配列生成前に照合し、生成後の長さも再確認する。旧v1–v5に存在しないperiod契約は遡及適用しない。この宣言値の整合性検査は、悪意あるZIP metadata自体の真正性や総展開量・RSS・CPU上限の証明ではない。
- Opt-in conditional PPO software diagnosticのcompleted resultは `ppo_conditional_diagnostic_result_v2` / `evidence_contract_version=2` を使う。fit済みpolicyを既存の `ppo_inference_bundle_v2` 形式で一度保存した後、manifest digestと完全なfeed feature schemaを指定して既存loaderで再読込し、observation schema等がfit契約と一致するpolicyだけをheld-out deterministic実行に使う。pre-action observation、action、step info、各step後のBookState、callback時点でcopyしたstateful execution evidenceは実行順を保つtraceとして保存する。evidence manifestはprotocol/source/recipe/runtime/held-out Dataset identityと、再読込・hash確認したbundleおよびtraceのdigest/raw SHA-256/sizeへbindする。`result.json` のpublish直前にもbundle manifest/policy、trace、evidence manifestのbytes・digest・SHA-256・sizeを再照合し、各artifactが同じreadbackのままの場合だけpublishする。失敗時はphase・fit回数・残存artifactのhashをfailure sidecarへ記録して再fitしない。旧completed resultは変更・backfillせず、policy bytesやtraceが保存されていない過去fitからは復元できない。このsynthetic software diagnostic evidenceはlearnability、G0-G3、economic performance、production/live authorityを与えない。PPO環境のexecution observerは省略時 `None` であり、通常のfitへ自動接続しない。
- 同じ入力・設定・identityからはdeterministicなidentityを得る。
- resultを見た後にevidence条件やthresholdを都合よく変更しない。

## Verified Dataset artifact pair

`load_published_market_dataset_artifact` returns
`(PublishedDatasetArtifact, MarketDataset)` in identity-first order from one
verified manifest parse and its matching array payload. The inspector delegates
to this pair loader; the existing dataset-only loader keeps returning
`MarketDataset`. The pair represents one loader verification pass and does not
lock the directory or promise an operating-system-level atomic filesystem
snapshot.

Dataset artifact v3 / identity v6 remain the default for datasets without
`funding_price_rate`; their identity arrays and funding arithmetic are unchanged.
Historical or explicitly constructed datasets with an event-price funding input
use artifact v4 / identity v7. V7 binds `funding_price_rate` immediately after
`funding_rate` in the canonical array identity, and v4 requires that exact array.
The reader rejects v3/v7 or v4/v6 pairings, missing or undeclared arrays, and
identity mismatches. Both file and verified-bytes readers require the physical
NPZ roster to match the manifest exactly: one `<name>.npy` member per declared
array, with no duplicate member names, normalized/truncated names,
extensionless aliases, extra or missing members. Bare NPY is rejected before array materialization. Raw arrays digest
verification precedes NPZ decoding, and reconstruction uses the explicit
physical member names. Valid compressed or reordered NPZ members retain their
Dataset identity if the raw arrays and manifest digests are correctly bound;
existing canonical writer bytes and historical artifacts are not rewritten.
Previously accepted malformed archives are rejected. This roster check is not a
comprehensive decompression or memory-resource bound. Dataset views preserve
the field when slicing rows.
Explicit variable-session identity v10 / artifact v7 additionally binds the
one-dimensional immutable datetime64[ns] array `session_open_at`, one open per
close including the first row. Older schemas never serialize this optional
field. V10 requires the array, exact observed rational close-to-close annual
frequency, explicit publication and event-price funding evidence. Both the
file and verified-bytes readers reject mismatched identity/schema, missing or
unexpected open arrays, numeric or nonrepresentable times, and altered opens
even when artifact digests are recomputed. A materialized view keeps the open
sequence and derives its own exact close-to-close frequency; it is not a
verified Dataset until explicitly content-identified.

The executor retains the v6 mark-notional calculation
`-Σ(quantity × mark × contract_multiplier × funding_rate)` on due rows. For v7,
`funding_price_rate` is the quote-currency funding amount per contract at the
funding event, so the calculation is
`-Σ(quantity × contract_multiplier × funding_price_rate)` on the same due rows.
Funding-boundary evidence v1 continues to encode mark-notional rates unchanged;
v2 stores the original event-price-rate vector and validates the corresponding
independent amount equation. These versioned software contracts preserve loaded
inputs and accounting semantics; they do not establish source authenticity,
historical completeness, a profitable strategy, or economic validation.

## Separate directional development composition

`data.features.price_channels` appends prior-window high/low boundaries relative
to the current completed close. It excludes the decision candle from extrema,
requires every window member to have been available, and derives a new content
identity while preserving source prices and economic arrays. The channel rule
only emits intent. The directional evaluator uses the existing shared-cash
executor, records ledger drawdown, and schedules real terminal closing orders.
Failed terminal fills remain holdings and fail the screen. This composition
does not change the canonical five-candidate suite or its historical decisions.

## Separate funding carry development composition

The paired carry capability assembles separate spot/perpetual quote-volume
series with published funding boundaries. It is separate from the directional
SingleSymbolStrategy/Study selection path. Monthly equal-base quantities use
observed prices and remain fixed between rebalances; matched partial orders keep
completing the same target. All orders, fees and funding use the canonical ledger.

Idle USDT is assumed available to futures; spot market value and synthetic short
sale proceeds are not futures collateral. Collateral equals canonical equity
minus spot value. Guard observed-close collateral, pre-fill open maintenance and
post-fill adverse-high maintenance before later funding credits. The fixed
research wallet ratios require observed-close collateral to cover 100%
of perpetual notional and maintenance must cover 50%. These are research guards,
not historical exchange liquidation tiers. Existing gap breaches
cannot be erased by an exit or future funding. Canonical forced termination is
invalid evidence, with unresolved pre-forced-flat position evidence retained.
Carry stops submit actual exits and cannot discard residuals or reset the stop.

The initial capability uses disclosed fixed research fees and perpetual-close
mark proxies, which block production eligibility. A profitable development
replay alone does not establish an operational winner.

The optional carry spot parser requires an externally evidenced halt calendar
bound before replay. It may insert a stale preceding-close valuation mark only
for a missing whole bin contained in a declared halt. It blocks fills and zeros
capacity in every intersecting hourly bin, preserves published prices and elapsed
time, and rejects unexplained, partial-bin or unanchored leading gaps. The default
Binance source remains strict. These stale marks are a valuation limitation,
never executable prices; reopened prices cannot backfill an earlier observation.

Prospective public evidence capture preserves spot/perpetual depth, mark quotes,
settled funding and venue clocks with raw bytes and request/receipt timestamps.
Eligibility means that all ten responses passed source checks; it is not order
permission or paper profitability. Clock reversal, response duration above five
seconds, cross-request span above ten seconds, future/stale futures quotes,
crossed/unordered books and invalid settlement history prevent publication.
The total span uses a shared monotonic anchor. All quotes must still be at most
five seconds old at final receipt, with at most one second of forward clock skew.
Spot REST depth is explicitly receipt-timed because its payload has no exchange
event timestamp. Quoted funding rates remain distinct from settled payments.

Recorded-depth paper matching uses only quotes received after a saved decision,
at most five seconds before execution and ten seconds after decision. Signed
integer lots consume a bounded fraction of the appropriate ordered bid/ask side.
Capacity accumulates exact decimal quantities across levels before lot rounding;
partial residuals remain explicit. The weighted fill includes an adverse buffer,
and taker fees are charged once with contract multipliers. Quantity and notional
admission can reject an order without altering the account. Market-notional
averaging and account-specific venue restrictions remain unmodeled.

The canonical book accepts optional independent valuation prices for a fill;
cash changes at the execution price while existing positions retain their marks.
The historical default still marks at fill prices. Paper execution must not
create a temporary equity peak by revaluing an existing holding at a new order's
fill price. Displayed depth is a modeling input, not a guarantee of real fills.
One snapshot's instrument capacity may be consumed only once by its future journal.

Forward evidence readers reconstruct market and rule summaries from exact raw
responses, verify sidecars, official URL rosters, hashes and capture-wide timing,
and reject partial/failed evidence or duplicate JSON keys. A supplied expected
digest binds the manifest to its caller. Historical verification does not imply
current freshness: consumption-time reads reject future receipts and expired
quotes (five seconds) or rule captures (one hour).

Current rule capture supports trading BTC/ETH spot and USDT perpetual pairs with
market orders. It intersects base and market quantity bounds and their positive
lot quanta, preserves disabled zero market steps and validates price filters.
Market notional applicability flags and averaging windows are retained. These
public metadata bounds do not reproduce private account restrictions or venue
average-price admission and cannot establish production order eligibility.

The prospective paper journal binds an immutable protocol digest to a contiguous
event hash chain. SQLite immediate transactions serialize compare-and-append;
identical idempotency keys/content return the original event, while different
content or a stale expected parent fails. Updates/deletes are unavailable and
database triggers reject them. FULL synchronization and startup recovery of hot
rollback journals preserve the committed prefix across process death. Protocol
identity is checked before recovery; event replay rechecks every canonical body,
hash, sequence and parent. Persistence alone assigns no execution or P&L semantics.

The paper engine rebuilds each decision/execution/gap command from its verified
source references and compares the complete result with the committed event.
It applies transitions on isolated copies and adopts them only after a successful
append. Captures must begin after the previous command; execution additionally
uses its saved decision and still-fresh bound rules. Each instrument's capacity
is consumed at most once per execution capture. Spot midpoint and published
perpetual mark value the account; actual exits use later depth and pay costs.
BookState exposes accepted exact quantities without a reporting-float round trip.

Newly published funding uses exact holdings strictly before settlement time,
including payments first received after an exit. Funding revisions cannot rewrite
cash; late/missing settlements and gaps remain permanent failures. Risk checks
precede funding credits and follow each chronological settlement group; only
simultaneous settlements net. Every later breach remains visible even after a
different permanent stop or the planned terminal close. New nonzero funding at
or before an earlier capture's settlement watermark is a permanent coverage
failure, including later simultaneous fragments; cash still settles once at
receipt, without retroactive edits. This may reject asynchronous publication.
Gaps preserve quantities
and the last actual observation time. No implicit liquidation or flatness is
allowed. Runtime-bound collection and future economic qualification are separate
from deterministic engine correctness.

Public collection checks its pinned protocol and complete source/runtime identity
before acquisition and commands. A process lock admits one collector. A separate
durable control database begins every cycle before network I/O and acknowledges
only fully committed cycles; restart with an unfinished cycle halts even if the
process died before the top-level failure marker. Untracked existing captures
are rejected. Failures preserve a permanent marker and, when the verified journal
can accept it, a gap command after reconciling any uncertain commit. No automatic
retry follows a collection failure. Before beginning another cycle, compare the
collector clock with the last committed command (or the frozen start before the
first command); an elapsed gap above the configured maximum is recorded as a
non-trading gap before network acquisition, preserving exact holdings and the
last actual marks at that time. No missed observations are backfilled. A fresh
quote can still be used to attempt actual exits, while the permanent quality
failure prevents the screen from qualifying. This detects a stale wake after a
completed cycle without claiming why the prior process stopped. Pending decisions
expire after ten seconds;
the terminal observation window ends 180 seconds after the fixed close, including
when acquisition itself crosses that boundary. These are operational controls,
not evidence that a prospective economic gate passed.

Collection liveness is separate from that evidence. The collector process writes an
atomic heartbeat; every exit, signal or console-close path and the external stale
check create the same permanent failure marker exclusively, so the first cause is
kept. A supervisor may relaunch only a child that died between cycles, inside the
frozen 180-second gap including the requested restart delay and a separate
launch margin, with no marker, no unacknowledged cycle and a bounded restart
count. It rechecks the read-only control state and actual elapsed time plus
the launch margin after the delay and before relaunch, preserving existing
failure/terminal/live-lock precedence. The poll, restart-delay and termination-grace OS wait
intervals have an absolute 900-second operational input ceiling; invalid
policies are rejected before launch. These are bounds on admission, not
hard real-time scheduler or launch guarantees. It never resumes an interrupted cycle, retries a
failed source request or edits the journal; a hard kill during acquisition therefore
still ends the screen. A duplicate or restarted launch against a live collector is
detected through the collector lock and ends as non-destructive contention (exit 4,
no marker). The external check defers its stale limit only while a live supervisor
is inside the bounded startup grace of a relaunched child. The attempt-2 tooling is plan-only until an explicit seal
and, separately, an explicit network launch, both gated by an Issue #810
authorization URL; they do not prove authorization or establish profitability.

New forward captures use `binance_forward_market_snapshot_v2`, explicitly binding
100 requested depth levels per side for each spot/perpetual symbol. All returned
levels are retained; more than the requested bound fails. The offline reader
still verifies historical v1 evidence against its exact 20-level URLs and bound,
without relabelling old captures. The fixed 10% participation, independent leg
fills, fee assumptions and unmatched-hedge stop are unchanged. Deeper observation
is not invented liquidity, and it cannot repair a previously rejected run.

The prospective screen is fixed at ninety UTC days and three thirty-day blocks,
sealed at least five minutes before start with 10000 virtual USDT and unchanged
paper cost/depth defaults. Require positive net profit, a positive causal marked
equity change in every block, and net profit exceeding recorded fees at the
realized trajectory. This fee headroom is not a dynamically replayed cost stress.
Require observed drawdown below 10%, funding receipts in every block, no unpaid
announced settlement for held quantity, no quality failure or nonterminal stop,
all four instruments actually filled, and a final flat account without intent.
Block marks use the last observation within 180 seconds before each boundary;
the final block includes actual exit costs and late settlement receipts.

The offline screen cannot run before close plus 180 seconds. It requires first
observation within 180 seconds, no observation gap beyond 180 seconds and a last
observation from close plus 120 to strictly before close plus 180 seconds. Rebuild
against the external protocol and event-tip anchors under the collector lock,
verify exact source/runtime identity, and reject incomplete control cycles or
unconsumed/missing source directories. Cadence follows future sixty-second slots
without fabricated catch-up observations. A quality-failed run may stop early
once actual exits have made it flat; it cannot qualify. Operational status checks
the journal chain only and must not claim raw-source financial validation.
Even `PAPER_SCREEN_PASSED` retains `production_eligible=false`: observed paper
marks, cost assumptions and public depth do not establish live fill guarantees,
intraminute drawdown, optimal returns or private-account suitability.

## Prequential forecast availability

Prequential forecast packet（`strategies/forecasts/prequential.py`）は、Data contractのsupervised label規則（`label_end_time < fit_cutoff`、両端点の `information_available=True` と `available_at < fit_cutoff`）を持つ `build_causal_forecast_training_set` だけからvintageを作り、fitterへdatasetを渡さずfrozenな `CausalForecastTrainingSet` だけを渡す。packetは `max_training_label_available_at < fit_time <= forecast_available_at <= decision_time` を構築時に強制し、`available_at > timestamp` の決定行はfail closedにする（採用labelは常にcutoffより前に公開済みなので遅延0のfitで成立する。`activation_delay_hours` はfit/配備のlatencyだけを表し、遅着labelや決定行のavailabilityを緩めない）。vintageのresidual varianceはin-sampleで、`max_training_label_available_at` は保守的な上界である。

## Development-only Phase 2 declared-source arrival fence

`trade_rl/evaluation/dev_realdata_study/trial_sources.py::DailyPanel.position` は将来のPhase 2のDailyPanel経由シグナル（T1/T2/T3/T6–T8）に限り、Datasetの `available_at` 宣言とUTC 00:00の実際のdecision時刻を照合する。日次markがその当日00:00まで未到着、またはfunding due eventが直後の最初の00:00意思決定まで未到着なら、該当日とそれ以降の歴史系列参照をfail closedとする。これは、過去日に本来未到着だった値から算出した指標を、後日のblend scalingで再利用することも避けるための保守的な拒否である。非日次・非fundingのbar遅延だけでは本経路を拒否せず、現在のdecisionより後に発生する遅延も過去の判断へ影響させない。次の日次判断より前に到着した過去のfundingは許容する。過去の封印結果、計算式、採用閾値、実市場データ利用履歴を再計算・再分類しない。T4/T5とPR-Cのprequential packetは別の入力経路であり、本DailyPanel gateの適用対象ではない。これはDataset自己申告のavailabilityしか確認せず、venue/source arrivalの独立した真偽やfunding sourceの真正性を証明しない。

## Development-only immutable daily signal inputs

`trade_rl/evaluation/dev_realdata_study/trial_sources.py::DailyPanel` の日次rows・timestamps・marks、全時刻配列、funding prefix、利用可否履歴は、共有する予測ソースへ渡す前にbyte-backedの読み取り専用NumPy配列として固定する。callerが値を書き換えたり `setflags(write=True)` で保護を解除したりして、過去の観測や後日のT1/T2/T3/blendの計算を変更できないようにする。元のDataset・配列のshape/dtype/値・計算式・過去の研究結果は変えない。このメモリ保護はソフトウェアの再現性だけを対象とし、取引所データの独立な到着時刻証明ではない。

## Development-only Phase 2 Ridge forecast binding

`trade_rl/evaluation/dev_realdata_study/trial_sources.py::RidgeDailyComponent` は開発用Phase 2のRidge forecast packetを日次配列へ変換する際、sourceとpanelの銘柄順を厳密に一致させ、各非null `ForecastPacket` の銘柄名・index・予測horizon・decision時刻を要求時点と照合する。欠損packetは従来どおりNaNとし、packet identityの不一致やoverflowはその日のcacheを書き込まずfail closedとする。正常に構築した日次cacheはimmutable bytesに裏付けたread-only NumPy配列で保持し、同一日付の再取得は同一オブジェクトを返す。正常packetのlog-to-simple変換式、既存研究条件・過去artifactは変えない。この照合だけでvenue到着やfit provenanceの独立認証、実運用の利益は成立しない。

## Development-only pre-cut causal evidence

`trade_rl/evaluation/dev_realdata_study/runner.py::_trace` は開発用の未来摂動検証に限り、各intervalの数量・cash・equityだけでなく、native observerの `SharedCashLedgerIntervalEvidence.to_mapping()` 全体をcanonical JSON bytesとして照合する。これには注文提出・取消・非約定・約定イベント、capacity/fundingイベント、fee/borrow/interest/dividend等のflow、before/afterの口座事実が含まれる。各decisionも `SharedCashPortfolioReplayDecision.to_mapping()` からrisk reason・HOLDなどの情報を照合する。旧traceのinterval/decision順序および数量・期間診断の位置を維持し、数値上のcash/equityが同じでも、future perturbationで変わったnative注文イベントを同一traceと誤認しない。

この照合は同一dataset identityの人工的な未来変更による**ソフトウェア因果性反証**であり、datasetの独立したvenue arrival/source timestampの真正性、予測fitの全履歴、unused/final data、実際の収益性を証明しない。過去の研究artifactやその当時の検証基準を上書きせず、新しいsource HEADで実行する将来のprobeにのみ適用する。

## 非目標

Lean coreが保証しないもの:

- profitability
- Production/live order authorization
- OHLCVから観測不能なmicrostructureの完全再現
- model complexityがedgeを生むという前提
- DB/UI/teacher pipelineが研究成立に必須であること

利益やlive suitabilityはarchitectureではなく、凍結した研究条件とunused-data evidenceで別途判断する。


### Opt-in fixed native execution Dataset (3d / 7d / UTC week)

The legacy continuous integer cadence, session calendar, v6/v7 Dataset and v3/v4 artifact identities retain their existing contract. Native fixed execution uses an explicit NativeBarClock (3d, fixed 7d, or Monday UTC week), a nonintegral exact Fraction frequency (365/3 or 365/7), a complete consecutive grid, and explicit availability and funding count/due/event-price arrays. Calendar months remain outside this fixed-clock execution admission. Dataset identity v8 binds the clock and reduced rational annual frequency, and artifact v5 writes both without float/nominal rounding. Both file-backed and verified-byte readers reconstruct the same contract; old artifacts must not contain native fields. Native fixed return payload v1 independently binds Dataset identity, base-bar interval, clock, exact elapsed ACT/365F years, rational frequency and values. Direct Fraction-frequency ReturnSeries construction requires an exact native tuple of ordered returns before normalization; unordered collections, mappings and overridden tuple iteration are refused. Legacy integer-frequency normalization is unchanged. Legacy candidate/research result artifact schemas are not extended to accept these native payloads.

Default fixed execution admits only identity-verified deterministic unlevered long-only MARKET IOC/GTC orders using completed previous-bar liquidity, a fresh executor, and nonnegative spot cash/inventory. Explicit order latency counts native bars; no DAY or intra-bar trigger model is admitted. The actual processing and preceding bar must be complete and available at their close (including an affirmative information_available mask; required and explicitly supplied native availability, lifecycle and execution-permission masks must be native boolean arrays, never coerced from unknown/numeric values), with no unsupported gaps, corporate actions, negative carry or funding events. Fees, nonnegative cash interest and next-open stateful terminal settlement reuse the existing engine. Funding aggregates can be stored but economic funding replay, delayed actual publication-to-decision/next-open scheduling, short/borrow and intrabar order ordering need separate verified source and accounting contracts. A complete coarse OHLC record is not evidence of a finer execution path or venue liquidity. Current coarse execution is a synthetic-model capability, not research authorization or provider authenticity.

The separate explicit `native_fixed_linear_carry=True` mode of `run_shared_portfolio_replay` / `SharedPortfolioSession` / `MarketExecutor` admits only verified v8 fixed 3d/fixed7d/UTC-week Datasets whose volume units are all CONTRACTS, with positive identity-bound contract multipliers and explicit funding price-rate products. The existing Spot builder remains Spot-only. This is a declared discrete linear model: at most one funding event per symbol per processing row, assigned by the caller to the close after actual next-open MARKET fills; nonzero rate/product pairs must imply a finite positive event price. A zero-rate event has no monetary effect. No aggregation of multiple or intrabar events is admitted. Borrow uses the post-open marked short notional, the identity-bound row annual rate and actual elapsed ACT/365F interval; borrow availability must hold throughout the declared window. Cash carry cannot be negative. Corporate actions, delayed/unavailable marks, gaps, isolated margin, leverage above one without explicit cross_strict, processing-bar capacity, stochastic slippage, non-MARKET orders, additional latency and partial-fill carry are refused. Shared portfolio replay/session requires terminal settlement (not a guarantee of successful flattening); it preflights the complete window before actor invocation, and the primitive validates each requested interval before executing. Initial decision row is not processed funding. Existing accounting, risk, liquidity, ledger evidence and exact rational native return payloads are reused. `runtime_execution_policy_digest(..., funding_price_rate_present=True, native_fixed_linear_carry=True)` binds this separately versioned execution mode. Defaults, old schemas and old policy digests are unchanged. The mode does not attest provider timestamps/borrow or support actual multi-event coarse derivatives, monthly derivatives or scheduled coarse decisions on this execution grid. Use the actual fine grid for intrabar/multiple funding evidence; never approximate it from coarse OHLC. Synthetic software only, no research or live authority.

For the default long-only execution of explicitly declared v8 fixed-native Datasets, the joint portfolio Gym constructor and reset, fresh PPO fit and v1/v2 inference bundle admission reuse the native execution predicates. Require verified Dataset identity, the supported deterministic long-only execution configuration (including the native isolated-margin roster limit and risk/execution leverage compatibility), and available active/tradable marks throughout the declared decision-to-settlement span, inclusive of the reserved terminal row. Funding, corporate actions and negative cash carry are refused on processed rows; the initial decision row is not a processed interval. The Gym retains its original immutable native Dataset binding through reset, fit and inference; swapping to another Dataset requires a fresh environment and cannot bypass admission using a copied legacy ID. Each native admission also matches the current Dataset window endpoints, all three interval clocks and the economic horizon against the bound objective; shifting an otherwise available window does not authorize a different financial period. Fit rechecks before optional training-runtime imports and attempt reservation, and inference rechecks before PPO deserialization. Per-interval execution guards remain in force. This is validation of the declared window, not future observations exposed to an actor, a settlement guarantee, or provider authentication. The integer-second financial clock supports the admitted fixed durations without changing the four raw action codes, objective, return or checkpoint schemas; the existing long-only executor still constrains proposals. Calendar-month execution, signed carry, legacy checkpoint migration and real-data or economic authorization are outside this default boundary.

For the separate declared fixed linear carry model, `SharedPortfolioGymEnv(..., native_fixed_linear_carry=True)` admits the exact same verified contract-unit v8 Dataset, cost and complete-window predicates as shared replay; the mode is fixed for the environment lifetime. The fixed financial clock and gamma-one settled equity objective remain unchanged, with native step counts for PPO/GAE and actual elapsed ACT/365F borrow. Construction, reset, fit and inference refuse invalid data, cost, objective or terminal reserve before starting sessions or loading checkpoints. The four existing action codes support LONG/SHORT/HOLD/FLAT under the canonical risk and execution owners; no alternative accounting path. The fitted transform uses `shared_portfolio_fixed_linear_carry_observation_transform_v2` and the training context uses `shared_portfolio_fixed_linear_carry_training_context_v1` only in this opt-in mode. Their digests bind the mode; the existing runtime binding pins the transform digest and checks matching mode, Dataset, clock, costs, roster and compatible forward scope. The loader checks the training/transform schema agreement and mode before checkpoint deserialization. The paired published-artifact replay requires the same explicit flag and forwards it to its single canonical session. Without the flag, the default fixed/monthly transform and training-context schemas apply; v1 transform payloads of any mode are refused (see the transform contract above). Existing scenario-v2 and four-family replay adapters do not admit this signed mode. No multi-event funding, calendar-month derivatives, arbitrary irregular/session learning or historical checkpoint migration. Synthetic software verification, not research or market authorization.

### Building the opt-in native fixed Spot Dataset from pinned bars

`trade_rl.data.build.native_spot.build_native_fixed_spot_dataset` is a separate, explicit native-fixed v8 builder, not an extension of the legacy timeframe string contract. It accepts an explicit requested 3d/fixed7d/UTC-week close grid, ordered independently pinned normalized Spot execution sources with a complete optional warm-up prefix, ordered `ClockedNativeFeatureGroup` sources/specs, and an explicit as-of timestamp. Every execution and feature source must use the opt-in NativeRawMarketSeries constructor, which checks actual boolean masks, explicit publication, exact integer funding counts and losslessly representable real numeric inputs before the inherited normalized storage conversion. Legacy RawMarketSeries retains its existing normalization contract and is not admitted into this builder even with identical normalized bytes. The native source type does not authenticate prior caller-side conversion or provider evidence. Execution sources must end exactly at the requested grid; all source clocks, lifetimes, complete normalized rows, publication cutoffs and pins are checked before calculating features. A group using the identical execution clock must use the execution source pins. The existing clocked native alignment owns feature windows, normalization, dependency availability and staleness; separate feature clocks can be finer or coarser without inventing prices or future events. The canonical four global channels reuse existing causal one-bar return and portable population-moment arithmetic. The native build configuration, source digest roster, as-of and normalized values are bound by the content identity. No legacy identities are changed.

`spot_raw_from_resampled` converts complete `NativeResampledBars` into the existing Spot raw contract, using the shared resampler to validate aggregate rows and preserving the chosen base/quote volume and actual publication timestamps. It does not authenticate original captures or prove original member counts; callers must retain their independent source and receipt evidence. These APIs reject unsupported funding/derivative multipliers, dynamic execution rules and incomplete ranges rather than silently inventing economic inputs. Static instrument rules are bound; the caller still supplies execution cost assumptions. Delayed publications remain delayed: unavailable close marks and their decision features are masked, and the current native replay boundary refuses them. This enables synthetic complete-grid artifact/replay testing, not delayed execution scheduling, real-data permission or economic authorization.

### Opt-in native calendar-month spot replay

The separate `build_native_calendar_month_spot_dataset` builder takes actual complete consecutive UTC-month closes and the same pinned strict Spot inputs as the fixed native builder. Identity v9 and artifact v6 bind the calendar clock and reduced observed ACT/365F frequency of the complete input grid, including the first complete bar. Both file-backed and verified-byte decoders reconstruct it. There is no nominal fixed bar length; bar-hours and fixed-hour conversion reject. The v8 builder and prior artifact/identity contracts remain unchanged.

Explicit shared portfolio replay with `native_calendar_month=True` admits this Dataset; the same stateful spot executor uses actual next-open fills, previous complete bar capacity, real elapsed cash-interest intervals (including leap February), no synthetic gap or interpolated price, and existing terminal reserve. The default executor/session/replay paths reject calendar-month input. Unsupported order/carry/market conditions still fail closed. `CalendarMonthReturnSeries` binds one actual processing close per return and exact elapsed years for the observed replay interval, not the whole source grid. `native_calendar_month_return_payload` and its decoder independently bind those intervals and Dataset identity; these payloads are not legacy run artifacts. Performance uses the existing duration-aware annualization; nominal fixed-frequency metrics and legacy OOS stitching reject the series. Rolling risk must explicitly select the matching native month clock. The default month mode is strictly Spot. Delayed actual marks, walk-forward and legacy research artifact admission remain unsupported. This is software-only synthetic-model capability, not economic authorization.

The separate `native_calendar_month=True, native_calendar_month_linear_carry=True` opt-in of shared portfolio replay/session and MarketExecutor accepts a verified v9 UTC-month Dataset with contract-unit volumes, identity-bound positive multipliers and explicit funding price-rate evidence. It reuses the declared single-close-event fixed carry accounting and window admission: post-next-open filled quantities receive at most one caller-declared funding event at each processing close, including explicit zero-rate events; borrow uses post-open short notional and actual ACT/365F month length. Cash interest uses the post-fill cash basis and actual elapsed duration, not 30 nominal days. Complete available active/tradable rows, borrow availability throughout, deterministic cross-margin MARKET execution (legacy unlevered; explicit cross_strict as above), previous-bar capacity, zero additional latency, no partial-fill carry, and terminal settlement for shared replay/session are required. Multiple/intrabar funding, unavailable marks, corporate actions, negative cash rate, market profiles, rule stress and sparse actor schedules are refused. The separate `native_calendar_month_linear_carry_execution_v1` policy digest distinguishes this mode from the existing fixed carry and Spot modes; the Dataset and calendar-return schemas and all existing digests remain unchanged. Terminal settlement is attempted, not guaranteed. This admits explicitly supplied discrete synthetic contract rows, not a derivatives acquisition builder, intramonth event reconstruction or venue attestation. The explicit signed learning mode described below uses this same replay contract.

The default Spot calendar-month shared-portfolio learning path accepts only a matching verified v9 UTC-month Dataset and `CalendarMonthFinancialClockContract`. Construction/reset/fit/bundle loading preflight the same complete available spot window including terminal reserve; no nominal 30-day conversion, late marks, corporate actions, funding, short inventory or unsupported execution settings. The original immutable Dataset remains bound. A gamma-one reward telescopes the actual native book equity deltas on fixed initial capital; GAE lambda is per native decision step, not elapsed-time decay. Rollout, latency and terminal reservations count native bars. The existing joint action/observation layout, shared session, training receipts and bundle container remain; the monthly clock and bound, observation transform and runtime binding use distinct versioned nested payloads. A monthly transform/binding has null fixed interval seconds, exact UTC calendar index-to-timestamp validation, actual elapsed seconds and native decision counts. Fit statistics stay restricted to actor rows; inference requires the same Dataset, compatible forward window at or after training stop and verified clock/transform/checkpoint identities before deserialization. The paired published Dataset/bundle replay passes the explicit calendar opt-in to the single existing executor. Regular-clock modes keep their own schemas and readers; this is not automatic migration of an older source-bound checkpoint. The fixed scenario-v2 and four-family manifest paths refuse the new monthly clock pending their own contracts. No economic performance, market-data authority, arbitrary irregular/session RL or intramonth execution is established.

The separate `SharedPortfolioGymEnv(..., native_calendar_month_linear_carry=True)` mode reuses the signed calendar-month replay admission above and the same `CalendarMonthFinancialClockContract`. It requires an identity-verified contract-unit v9 Dataset, a settled gamma-one objective, a complete valid window and the same deterministic execution constraints; validates before reset, fit, and checkpoint loading; and refuses fixed carry, session clocks, order profiles and incompatible execution/borrow/funding inputs. The native action layout, exact UTC window, actor-only fit statistics, actual elapsed cash/borrow and equity-delta rewards remain shared. The transform uses `shared_portfolio_calendar_month_linear_carry_observation_transform_v2` and training context uses `shared_portfolio_calendar_month_linear_carry_training_context_v1`; the unchanged calendar-month runtime binding pins the distinct transform digest and checks the exact mode and forward window. The reader requires schema/clock/mode agreement before deserialization. The paired published Dataset/bundle replay explicitly passes the signed month flag to the single canonical session. The fixed, Spot and session modes keep their own schemas. Fixed scenario-v2/four-family manifests, intramonth funding events, venue authentication, historical checkpoint migration and real economic execution remain outside scope.

### Opt-in elapsed-duration session replay and learning

`run_session_elapsed_portfolio_replay` in `trade_rl.evaluation.session_returns` is a wrapper around one canonical settled shared-portfolio replay, not a new execution engine or automatic change to legacy SESSION behavior. It requires a content-verified SESSION Dataset, explicit caller-established expected UTC nanosecond boundaries (initial mark and every processing close), and either expected whole-second nominal processing-bar duration matching the Dataset (each interval at least that duration) or independently pinned per-row opens for the v10 variable-session mode described below. The exact expected sequence is compared before calling the actor. This binds the supplied grid; it does not authenticate an exchange calendar, infer why a gap exists, or detect a session omitted from both the expected sequence and Dataset. The caller is responsible for independently establishing the complete sequence. The default Spot mode requires complete available active/tradable unit-multiplier Spot rows, no processed funding/corporate actions/negative cash carry, deterministic long-only unlevered MARKET with previous-bar capacity, and terminal settlement. The existing session accounting owner still splits elapsed time into the gap before the next open and nominal or explicitly declared processing bar, applying cash interest to the corresponding cash basis. Latency counts native observed bars. No synthetic intragap trades or price path. Replay must actually return all declared intervals with no economic termination, no pending orders and exact flat inventory; otherwise the adapter refuses to return completed elapsed evidence.

`SessionElapsedReturnSeries` records the exact initial and processing-close UTC ns boundaries, base-bar simple returns, exact ACT/365F elapsed years and reduced rational observed frequency, including the time spent closed. The frequency is descriptive, never a nominal fixed annual count, even when integer-valued. `evaluate_session_elapsed_annualization` shares the existing duration-based native risk arithmetic: annual arithmetic drift sum(r)/T, residual volatility sqrt(sum((r-mu*t)^2)/T), zero-target downside sqrt(sum(min(r,0)^2)/T), ratios from these values. It describes interval returns and duration, not independent increments or a compounded annual return. Exact residual centering preserves zero risk for duration-proportional binary returns. In the shared native duration metric, a subnormal residual or downside norm is recovered from the exact variance before rounding the annualized value; an unrepresentable nonzero drift or risk is refused rather than reported as zero. Ordinary magnitude arithmetic is unchanged. `evaluate_performance` dispatches to this path; legacy fixed-frequency paired/seed statistics and OOS stitching refuse duration-bound series. `session_elapsed_return_payload` and its strict reader bind the Dataset ID, selected indices, complete boundary sequence, exact duration/frequency and values in separate `session_elapsed_return_series_v1` payloads, not legacy research/run schemas. This does not prove independent return provenance. Existing calendar-month and fixed/legacy identities, ordinary numerical contracts and default session replay are unchanged; the shared native duration metric also applies the tiny-risk correction to calendar-month and fixed-native inputs. The explicit variable-session replay below supports per-row processing duration. Actual venue schedule acquisition and attestation remain outside this contract.

The default Spot session learning path uses `SessionFinancialClockContract` on the same verified SESSION Dataset and reuses the shared session Spot window/cost admission for Gym construction/reset, transform fit, PPO training and checkpoint loading. It binds the original immutable Dataset and exact independently declared whole-second close sequence (including the terminal row) to its settled financial objective; a change of clock mode cannot bypass preflight. No market order profile or fixed/calendar signed mode is admitted. The default Spot session uses strict Spot cash and gamma-one equity increments; latency and GAE lambda count observed steps, the elapsed-UTC observation component uses real seconds. No alternative execution or carry algorithm. Distinct `session_financial_clock_v1`, `bound_session_objective_clock_v1`, `shared_portfolio_session_observation_transform_v2`, `shared_portfolio_session_observation_runtime_binding_v1`, and `shared_portfolio_session_training_context_v1` nested payloads pin the grid and mode; the fixed/carry/month modes keep their own schemas. Transform and runtime binding strictly verify actual per-index timestamps, and the same-Dataset forward join matches the pinned training and forward sequences and nominal processing duration before policy deserialization. Interior boundary changes cannot be authorized by merely rehashing a declaration. Immutable session clock/transform digests are computed once, not per decision. Training refuses a session context exceeding the existing 16 MiB metadata read bound before reserving an attempt root. Paired published-artifact inference uses the single session elapsed replay and its exact-settlement requirement. Fixed scenario-v2 and four-family adapters remain outside this explicit session contract. The fixed-nominal mode itself does not admit variable processing duration; the distinct variable-session contract below does. No real-data calendar attestation, intragap trading, source-bound checkpoint migration, or research/economic authority.

The separate `native_session_linear_carry=True` opt-in of the session elapsed wrapper, shared portfolio replay/session and MarketExecutor accepts an identity-verified SESSION contract-unit Dataset with explicit nominal processing duration in whole seconds and event-price rates. The wrapper compares the caller-pinned complete UTC boundary sequence and nominal seconds; the lower-level replay binds and validates the Dataset's actual interval and returns duration-bound series, not an inferred venue calendar. Use the wrapper for complete settled-window admission. The shared executor checks the whole requested window before actor execution and each requested transition: available active/tradable rows (an affirmative information mask is required even when the publication timestamp is timely), borrow available throughout, intervals at least the explicit nominal duration, at most one declared close-assigned event per symbol and processing row including zero-rate events, finite positive implied event price for nonzero rates, no corporate actions or negative cash rates. Deterministic unlevered cross-margin MARKET with previous-bar capacity, zero latency, no partial-fill carry, no sparse actor schedule, no market profile or rule stress, and terminal settlement for replay/session are required. The row annual rates are caller-declared across the interval: gap borrow uses the pre-open old quantity at the previous close mark, processing borrow uses the post-open quantity at its open mark; both use actual ACT/365F durations. Cash carry reuses existing gap/processing bases with no compounding of the same interval's gap delta. Funding applies once at the processing close on post-open inventory. No intragap fill, price path, multiple/intrabar funding reconstruction or venue authenticity. Supplied event-priced session availability, lifecycle, feature and permission masks must be native boolean arrays; supplied funding counts and due flags must be exact integer/boolean evidence before storage coercion. Legacy non-event-priced Dataset normalization and valid persisted identities are unchanged. The distinct `native_session_linear_carry_execution_v1` policy digest binds this gap/processing carry model; Dataset and session-return schemas and previous policy digests remain unchanged.

The variable-session modes use a v10 Dataset and either the
same signed linear carry flag or strict Spot. Callers supply `session_open_at` alongside
`timestamps`; every open and close must be losslessly representable in UTC ns
and whole seconds, each open must precede its close by a positive representable
duration, and each later open must be at or after the preceding close.
`nominal_bar_hours` must be absent; `bar_hours` fails closed, and
`periods_per_year` must be the reduced Fraction of observed close-to-close
interval count divided by actual ACT/365F elapsed years. The elapsed wrapper
requires independently established `expected_session_open_ns` as well as
`expected_boundaries_ns` for every row in its window, including the initial
row; a nominal duration is forbidden. The lower-level executor/replay
binds the verified Dataset's own opens and does not attest independent
calendar completeness. The gap and processing durations are the exact
integer-ns differences previous close→open and open→close; both reuse the
existing gap/processing cash and borrow bases, with close-assigned single
funding for signed carry only, previous-bar capacity and next-open settlement unchanged. The new
`variable_session_open_execution_v1` execution digest separates this policy
from the corresponding fixed-nominal policy; old policy, Dataset and artifact
identities are preserved. The existing session return payload pins v10's
Dataset ID and the close grid, so its identity also binds the declared opens.
For variable-session Spot the wrapper selects the separate
`native_variable_session_spot=True` lower-level opt-in. It requires strict
cash-only long inventory, unit-multiplier base/quote Spot volumes, the same
complete available Spot row contract (including no declared funding event,
even a zero-rate event, on any processing row), deterministic unlevered
MARKET and previous-bar capacity. Profiles, rule stress and sparse actor
schedules are refused. Lower-level replay/session requires terminal
settlement; the elapsed wrapper additionally requires a complete flat result.
The executor binds the verified Dataset and revalidates configuration and
processed rows; a legacy Dataset or mutable incompatible configuration cannot
retain this mode's digest. Even an integer observed frequency emits a
duration-bound series, not fixed annualization. No new cash, fee or fill
algorithm is introduced. Legacy execution and legacy close liquidation
still refuse variable-session inputs. Multiple or intrabar funding,
independently observed intrabar liquidation order, and venue calendar
acquisition remain outside this contract.

`trade_rl.data.build.native_spot.build_native_variable_session_spot_dataset`
constructs the existing v10 Dataset directly from a caller-established complete
open/close grid and independently expected `ClockedNativeSource` pins computed
with `variable_session_spot_source_digest`. The latter uses a distinct
`variable_session_spot_raw_source_v1` namespace and binds the same normalized raw
array roster, instrument contract and explicit opens. All execution sources
must use strict `NativeRawMarketSeries`, match the entire declared grid
(including caller-selected warm-up rows), have complete published/tradable
source bars, be within the instrument lifetime and as-of cutoff, and use
unit-multiplier base/quote Spot volume with static rules and zero funding
events. A delayed actual receipt is retained and masked at its close; it does
not become timely by being inside the later as-of cutoff. All pins are
checked before features are computed. The ordered same-session price/volume
`FeatureSpec` tuple has no legacy timeframe; features reuse the existing
native event calculation, dependency publication and elapsed-age alignment.
Fixed/month/variable-session builders share the Spot Dataset assembly,
normalization arrays and static rule handling. Variable-session build and
normalization metadata use distinct v1 schema names, without changing the
v10 Dataset/v7 artifact contract or old fixed/month identity.
For a file-backed calendar, `trade_rl.data.session_calendar.PinnedSessionCalendar`
and `load_pinned_session_calendar` admit the exact bytes of an independently
pinned `explicit_utc_session_calendar_v1` receipt (16 MiB maximum, SHA-256
and exact size, no-follow regular-file read, strict JSON). The six wire fields
are `schema_version`, `venue`, `calendar_id`, `available_at_ns`, `opens_ns`
and `closes_ns`. Open/close values are finite whole-second UTC ns integers,
at least three ordered nonoverlapping rows. The declared receipt is finite
UTC ns and must be no later than the first open and as-of when used: a single
later-revised schedule cannot masquerade as an ex-ante calendar. Receipt
metadata and the exact calendar byte pin are bound to the Dataset by passing
`session_calendar` to the builder; both full arrays must match. Existing
array-only calls keep their original identity. Neither hash equality nor a
caller-supplied receipt proves who published a calendar or when.

`trade_rl.data.native_resampling.resample_complete_session_bars` uses this
calendar independently of the OHLCV inputs. Each interval must contain
exactly its full fixed-clock members (including matching phase), and the
ordered member roster must cover every requested session and no off-session
row. The existing complete native resampler owns OHLCV aggregation, precise
volume summation and maximum member publication time; no artificial
overnight or weekend bars are added. Both resampling paths refuse the
never-published sentinel even at the maximum representable as-of. The
resampled arrays can be used to construct strict NativeRawMarketSeries and
the existing variable-session source pin. An independently established raw
source pin is still required. The supported calendar acquisition boundary is
the pinned normalized file/bytes supplied by the caller; network fetching
and authentication for an arbitrary venue, changing calendars during an
interval, separate higher-clock session features and derivative acquisition
are outside this bounded contract.

Multiple funding events across a coarse decision interval are supported on
the actual finer execution grid via `run_clocked_native_portfolio_replay`
with `execution_mode="linear_carry"`: each event is bound to its own actual
fine close and price-rate product, with open fills, borrow, margin and
terminal settlement on the existing engine. Coarse execution still admits at
most one declared close event per processing row. Intrabar event ordering
relative to fills and adverse extrema cannot be inferred from OHLC; multiple
events within one processing row remain explicitly rejected. Never collapse
opposing-rate events into one aggregate or manufacture a finer execution
path. These are supported-model boundaries, not claims of arbitrary venue
authentication or economic authority.

Variable-session shared-portfolio Gym/training/inference accepts the same
v10 Dataset only with an explicit `SessionFinancialClockContract` containing
the independently declared `session_open_ns` and `boundaries_ns` for all rows
in the selected window and `nominal_bar_seconds=None`. The complete open
grid uses whole-second finite UTC ns, positive representable processing
durations and no overlap. Both grids must match the verified Dataset before
reset, transform fit, training or policy deserialization. The original
Dataset and fixed-vs-variable clock mode remain bound; gamma-one equity
increments, native-step GAE/rollout/latency/terminal reserve, and elapsed
observation time retain their existing semantics. Spot and signed carry
reuse the corresponding replay admission and accounting, not a new engine.

The clock and bound use `variable_session_financial_clock_v1` and
`bound_variable_session_objective_clock_v1`. Spot/signed transforms use
`shared_portfolio_variable_session_observation_transform_v1` and
`shared_portfolio_variable_session_linear_carry_observation_transform_v1`;
the matching training context schemas are
`shared_portfolio_variable_session_training_context_v1` and
`shared_portfolio_variable_session_linear_carry_training_context_v1`.
The separate `shared_portfolio_variable_session_observation_runtime_binding_v1`
includes the forward open/close grids and the frozen transform digest.
The same-Dataset forward join checks the entire training and forward grids
including the initial row, mode and objective/cost/risk semantics before
loading a policy. A rehashed incorrect interior open cannot substitute for
the actual Dataset. Fixed-nominal session schemas and digests remain
unchanged, and the existing session metadata size cap still applies.
Paired published-artifact inference supplies both pinned grids to the single
elapsed replay and requires its complete settled endpoint. Fixed scenario-v2
and four-family paths still refuse session clocks. No automatic historical
checkpoint migration, venue attestation, research or live authorization follows.

The same explicit flag in SharedPortfolioGymEnv requires the existing SessionFinancialClockContract and settled gamma-one objective, with the same complete-window preflight before reset, fit and loading. It rejects mixed modes and mutable invalid cost/grid settings. Observation transform and training context use the separate `shared_portfolio_session_linear_carry_observation_transform_v2` and `shared_portfolio_session_linear_carry_training_context_v1` schemas, while the unchanged runtime binding pins the transform digest and exact forward clock. Mode/schema mismatches fail before checkpoint deserialization. The paired published-artifact replay passes the same flag to the single session elapsed adapter. The Spot session and fixed/month modes keep their own schemas. No source-bound checkpoint migration, fixed scenario-v2/four-family admission or economic authority.

### Publication-gated native decisions on a real fine execution grid

`trade_rl.evaluation.clocked_native_replay` is an opt-in composition, not a
second executor or a relaxation of the coarse v8 mark-admission rule. Choose
one exact bound decision group from either the existing clocked feature
overlay on a verified continuous fine-grid Dataset or the existing v8
native fixed spot builder. The overlay retains its larger and aligned
interval restriction. For v8 native fixed spot builds, an independently
pinned larger feature clock need not nest in the actual 3d/fixed7d/UTC-week
execution grid: for example, a calendar-month close on Thursday may become
actionable at Monday's actual close, not at an invented Thursday execution
row. Match the build configuration digest, execution clock, feature and
instrument rosters and selected raw source pins. All selected group symbols
must share a complete native close grid and strict `NativeRawMarketSeries`
receipt arrays. Every decision interval must be longer than the execution
interval. Identity is content binding, not source/provider authentication.
The fine execution grid contains actual complete source bars; coarse OHLC
is never disaggregated. The existing Dataset/return identities, exact
rational annualization, fee and terminal settlement owners stay unchanged.
V8 scheduled replay admits only strict spot, not linear carry.

For each declared coarse close, the latest receipt over the whole group
determines the earliest possible actor time. Pick the first fine close at or
after that receipt (an exact timestamp tie follows the existing close/
next-open convention). A one-nanosecond delay moves the decision to a later
fine close. The admitted fine Dataset timestamp unit is normalized to exact
nanoseconds before grid or receipt comparisons; valid coarser-unit storage
does not change the schedule or accounting. Never schedule an earlier warm-up bar, catch up a missed
decision at window start, or act at/after the next declared coarse close.
Fixed elapsed and UTC-week expiry use exact elapsed nanoseconds; UTC-month
expiry uses the next calendar month, not 30 days. Outside-window and expired
slots are explicit, with the actor window taking precedence. This gates raw
bar publication; feature-specific warm-up, dependency readiness, masks and
staleness remain the existing as-of builder/overlay and policy's responsibility.

`run_clocked_native_portfolio_replay` reuses the common shared replay on every
fine interval. It calls the supplied policy only on admitted slots, proposes
exact-quantity HOLD otherwise by default, and leaves hard risk and terminal
flattening to the native owner. The default execution_mode="strict_spot" retains
deterministic, unlevered long-only strict spot cash and no fine funding
events. Explicit execution_mode="linear_carry" uses the same shared
signed-position cross-margin engine with gross leverage limit at most one
and full collateral. This mode is not the strict cash/inventory invariant.
It requires identity-bound v7 fine funding price-rate products, zero or
one close-assigned event per symbol/row, matching funding due/count,
zero rate and price-rate outside event rows, consistent zero-rate events,
and a finite positive implied event price when the rate is nonzero.
Fine/coarse contract multipliers and volume units must agree. No split
or dividend is admitted in this linear model. Borrow availability/rate
are the existing declared fine Dataset inputs, not venue attestations.
The existing executor owns native order admission, signed position sizes,
fees, cash carry, borrow and funding; it applies funding to the post-open
fill positions at each processing close using the explicit event
price-rate product, not an inferred close price. A zero position at the
terminal processing close has no funding exposure. Borrow uses the
existing post-open-fill book valuation (processing open mark before the
close mark) and actual elapsed year fraction.
These are discrete bar-model assumptions: the arrays do not prove actual
event timestamps, execution-time financing, or provider authenticity.
An intrabar or multi-event funding source requires a separate contract.

Both modes require deterministic MARKET, previous-bar capacity, and available,
active and tradable fine marks throughout the replay range. The default still
requires zero additional latency and no pending partial-fill carry. Explicit
`continue_pending_orders=True` selects the shared sparse actor v3 path above,
requires cross margin and admits fine-bar order latency and the configured
native partial-fill carry behavior; it does not recall the coarse actor or
refresh the original order's quantity/eligibility on off-schedule rows. The native
terminal reserve is excluded from the actor window. An optional
`terminal_reserve_bars` counts fine execution intervals, not coarse decisions;
its native positive-integer value can extend the native default of latency
plus one interval (one under the default zero-latency mode) and must leave
at least one actor interval. The schedule and shared
replay use the same native reserve calculation. No policy calls occur in
the reserved tail, even when a new coarse receipt arrives. The common
terminal flatten path attempts settlement on each reserved interval under
the same risk, previous-bar capacity and configured remainder policy.
The terminal path reconciles to flat, not to an old pending entry. This is
not a guarantee of a flat final book. Borrow denial can
prevent new shorts; insufficient liquidity or termination can prevent
actual settlement. Inspect the returned book and ledger. Planned slots and observed actor calls are
distinct facts. Returns/fees/carry remain on the fine execution cadence;
sparse actor calls do not change annualization or the meaning of existing
artifacts. The runtime execution-policy digest distinguishes strict spot
from the signed native path, and Dataset identity binds the declared
economic arrays; retain the mode/config and captured ledger as evidence.
The same bound Dataset can serve multiple policies without repeating
feature construction. This does not admit native calendar-month execution,
non-MARKET pending orders, leveraged margin or intrabar funding, RL
checkpoint migration, provider authentication
or economic authorization.
