## このページで答える問い

PPOは何を観測し、actionをどう売買意図へ変え、どの時点でhard risk・約定・reward計算を通るのか。

学習時だけ使える情報をpolicyへ混ぜず、実行時も同じObservation schemaを使うことが中心契約です。歴史的なv2は5区分、保有期間を扱うv3は約定後の保有年齢を追加します。

## PPO Observation v2/v3

Observation v2のpolicy inputは次の5区分を固定順序で持ちます。

| 順番 | 区分 | 意味 |
| ---: | --- | --- |
| 1 | `local_values` | 選択した現在時点のローカル特徴量 |
| 2 | `local_available` / finite mask | 値をpolicyへ渡してよいか |
| 3 | `local_staleness` | 選択featureと同じ順序の鮮度遅延 |
| 4 | `current_intent` | 現在のSHORT / FLAT / LONG状態 |
| 5 | `current_weight` | 現在のportfolio weight |
| 6 | `position_age_bars`（v3のみ） | 実際の約定数量から数えた保有年齢 |

```text
local_values
    + local_available / finite
    + local_staleness
    + current_intent
    + current_weight
    + position_age_bars (v3)
              ↓
       _encode_observation
              ↓
      PPO observation vector
```

Observation v3はv2の5区分をそのまま保ち、末尾に
`min(position_age_bars, 504) / 504` を加えます。年齢は直近のactionではなく実際のsigned fillから更新します。最初の非ゼロfillは1、保有が続く区間は1ずつ進み、実際にflatになれば0、保有方向が反転したら1へ戻ります。

初回canonical M2のpolicy inputにはsymbol IDやdataset-global aggregateを入れません。さらにfit対象を一部銘柄へ絞る場合、選択したlocal featureもfit-scope外symbolへ依存していないかDataset build identityから確認します。cross-sectional rank/dispersionはstrict subsetではrejectし、reference-relative featureはreference symbolがfit scope内にある場合だけ許します。これはrowを除くだけでholdout symbolの情報が残る経路を閉じるためです。

## PPOの最小保有期間

`minimum_hold_bars`は、実際の保有年齢が指定bar数に達するまで、policyが自発的にFLATまたは反対方向へ変える意図を抑えます。年齢は予測actionではなく実約定数量から進めるため、partial fillやflattenも状態へ反映します。hard riskは期間中も常に適用され、必要なら縮小・flattenできます。したがって最小保有期間は取引を必ずその長さ保持する保証ではありません。

正の保有期間には、年齢を観測できるObservation v3が必要です。比較ではH=0のbaselineも候補と同じv3を使い、seedごとにPPOを新しく学習します。この要因が測るのは同じ売買を単純に長く持つ効果だけではなく、最低滞在ルールを与えたPPOシステム全体の変化です。

## 学習時の銘柄スケジュールは2方式

`fit_ppo_strategy`の既定は従来どおり`sequential`です。1つの`PPOTradingEnv`がfit対象銘柄をfull-window episodeごとにround-robinするため、既存のStudyやcandidateの意味は変わりません。

fit対象が複数銘柄なら、requested `total_timesteps`をSB3の2048-step rollout単位へ切り上げた実効budgetが、全fit銘柄へ最低1 full agent episodeずつ届くことも事前に確認します。足りなければ学習を始めずfail closedにします。terminal settlementの内部barはagentがactionを選ばないため、このcoverage step数には含めません。

`interleaved`は明示的に選ぶ別layoutです。fit対象の各銘柄について1銘柄だけに固定した同じ`PPOTradingEnv`を1個ずつ作り、`DummyVecEnv`で同じPPO policyへ渡します。 各envの**active symbol**は1銘柄ですが、featureが参照してよい**information scope**は全fit銘柄rosterです。envを直接作る場合はinformation scopeを省略するとactive symbolだけをscopeとして検証するため、holdout依存のcross-asset featureを迂回できません。`rollout_steps_per_env`はcallerが明示し、全envを合わせたrollout sample数がminibatch size 64で割り切れなければfail closedにします。`total_timesteps`、Studyで固定したObservation schema、reward、hard risk、約定・会計、network、entropy係数は変えません。

```text
sequential（既定）
  1つのenv: BTC full window → ETH full window → ...

interleaved（opt-in）
  BTC固定env ─┐
  ETH固定env ─┼─ DummyVecEnv → 同じPPO policy update
  ...         ─┘
```

これは学習データの並べ方だけを変えるopt-in capabilityです。結果盲検のCPU synthetic timing（2銘柄、各513 bars、8 features、seed 11、2,048 requested/realized transitions、warm-up後3回交互測定）では、interleaved/512はsequentialより中央値で13.9%短かった一方、policy hashは異なりました。この速度測定は合成データ上に限られ、実データの学習時間・経済的優位性・利益を示しません。interleavedのseed安定性やproduction適性も未評価です。candidate evidenceはrequested/realized transition数を保存し、layout比較では両条件のrealized transition数を揃えます。developmentで比較するときはlayoutと`rollout_steps_per_env`を結果を見る前に別実験として固定します。学習deviceはCPUへ固定し、実行マシンのGPU有無だけでpolicy学習経路が変わらないようにします。なお、`DummyVecEnv`はsub-envへ異なるreset seedを配るため、execution乱数まで同時に変えないよう`slippage_std > 0`の確率的slippageはinterleavedではfail closedです。

PPOへ渡す主要constructor/policy設定もコードで明示します。learning rate、rollout長、batch/epoch、discount/GAE、clip、advantage normalization、entropy/value係数、gradient clip、gSDE/target-KLに加え、MlpPolicyのTanh、orthogonal init、FlattenExtractor、shared feature extractor、Adam epsを固定します。これはSB3 2.3.2で既に有効だった値を明文化するもので、performanceを見た調整ではありません。ただしSB3/PyTorch内部の学習実装そのものを複製しているわけではないため、依存versionは引き続きimplementation identityの一部です。

CandidateSuiteでは、event-time window `timestamp < fit_cutoff` を維持し、選択fit symbolのDataset-declared `available_at` がPPOのinclusiveなtraining intervalとreward / terminal-settlement endpoint全体でcutoff以下かを、Ridge / LightGBM / PPOのどのfitよりも先に検証します。同時刻のavailabilityは許し、late rowを切り落として学習を続けずfail closedにします。これはdeclared cutoffを持つ `run_lean_candidate_suite` のpreflightです。generic `fit_ppo_strategy` へのcutoff追加や、runtime account-mark visibilityの保証ではありません。

## 学習stepの全体像

```text
現在時点の市場・portfolio状態
            │
            │ 1. 選択したObservation v2/v3を符号化
            ▼
      PPO observation
            │
            │ 2. policyが離散actionを選ぶ
            ▼
         PPO action
            │
            │ 3. SHORT / FLAT / LONGへ変換
            ▼
        proposal_weight
            │
            │ 4. hard risk
            ▼
        target_weight
            │
            │ 5. MarketExecutorで約定・会計
            ▼
 interval_net_return + BookState
            │
            │ 6. reward = log1p(interval_net_return)
            ▼
      次のObservation
```

actionが直接rewardになるわけではありません。必ずriskとexecution/accountingを通ります。

## 1. 観測を符号化する

利用不能またはnon-finiteなlocal valueはmaskし、stalenessを同じfeature順序で持ちます。現在のintentとweightも含め、固定順序の`float32` vectorへ連結します。

入力値の標準化は明示的に選べる追加機能です。学習対象の期間・銘柄だけで平均と標準偏差を計算し、学習中も評価中も同じ係数を使います。欠損値は標準化後も0とし、利用可否・鮮度・保有状態の意味は変えません。既定では従来の値をそのまま使います。

保存したPPOは、標準化の有無にかかわらずモデルbytesだけでは再利用しません。fit済みstrategy自身がtraining Datasetから得た選択feature名を保持し、inference bundleへObservation schema、選択featureのindex/name、model bytes、必要なら標準化係数を一つのdigestで固定します。保存時はcallerが渡したfeedの選択feature名をstrategy自身のbindingと照合し、読み込み時もmanifestからそのbindingを復元して現在のfeature順序と照合します。featureの意味がずれた、model bytesが置き換わった、必要な係数が一致しない、といった場合はpolicyを読み込む前にfail closedにします。過去のnormalized-only bundleは読み取り互換を維持しますが、単独のhistorical `model.zip`を自動的に安全なdeployment artifactへ昇格させません。利益が改善するかは、別の実データ比較で判定します。

保存は一時領域で完成させてからまとめて公開します。保存先ディレクトリが別プロセスによって直前に作られた場合も、空であっても置換しないOS側の排他renameを使います。Linux/macOSでは専用のno-replace操作を必須とし、利用できない環境では安全に公開を拒否します。Windowsの短いファイルロックには有限回の再試行を行い、保存先が現れた場合や再試行が尽きた場合は失敗として扱います。途中までコピーしたモデルを成功として公開することはありません。

このcontractを固定することで、学習時にだけ便利な情報を後から追加してバックテストを有利にする余地を減らします。

## 2. policyがactionを選ぶ

PPO policyは選択されたObservation schemaから離散actionを返します。このactionはまだ注文ではありません。

## 3. actionを売買意図へ変換する

離散actionを`SHORT` / `FLAT` / `LONG`へ写像し、現在のportfolio状態からproposal weightを作ります。

同じintentを維持する場合、価格driftだけを理由に毎decisionで機械的に元weightへ戻すのが標準ではありません。標準はquantity-preserving holdです。

分割では実保有と未約定分を含む目標数量を同じ比率で換算します。また、評価用のマーク価格と取引価格が異なっても、保有継続だけで数量は増減しません。数量換算には口座の評価価格を使い、注文の価格基準は取引価格のまま維持します。

## 4. hard riskを通す

PPOもrule strategyと同じrisk上限を守ります。既定設定で提案が有限かつ実行上限内で、drawdownが`[0, 1]`なら、risk変換が厳密に何もしないため環境は投影呼び出しを省いて同じtargetを渡します。異常なdrawdown、上限を超える提案、明示されたrisk設定は`PreTradeRisk`の検証・投影へ進みます。

学習用のリスク設定は明示的に指定でき、episodeをresetしても同じ設定を使います。省略時は従来の設定を保ちます。学習と評価で保有上限や下落時の縮小条件が違うと、同じ売買意図でも約定やコストが変わります。両者を合わせる実験ではリスク設定だけを変更し、報酬・観測・学習データの並べ方は別の比較として扱います。

PPOでも `max_turnover` と `drawdown_deleveraging` はそのstepのtransient risk projectionです。`max_turnover` が静的hard capと同時に発火しても、そのstepのtargetを `desired_quantity` へ書き戻しません。これにより反転actionの元proposalを保持したまま次stepのturnover projectionを再計算できます。transient理由がない静的hard capだけはbounded proposalとして再束縛します。このproposal/risk state分離はcanonical replayと同じです。

## 5. 約定・会計を通す

制約済みtargetを`MarketExecutor`へ渡し、fill、cost、funding、borrow、BookState、区間net returnを共通経路で更新します。

stepの`info`では、risk後の`target_weight`と約定後の`realized_weight`を分け、risk理由、fill ratio、requested/filled turnover、cost・funding・borrow・dividend・cash-interestの金額、termination理由も返します。policy判断・risk制約・partial fill・carryを同じ値として扱わないための診断情報です。

PPO環境はreset開始行、stepの現在行と処理対象行、各terminal-settlement行を確認し、raw rowの `available_at` が同じ行のtimestampより後なら処理を停止します。これにより宣言された遅着価格を初期weight、risk、約定、terminal observationへ通しません。`information_available=False`だけでは拒否せず、同時刻は許します。独立availability clockのない明示`mark_price`や、PPO外の直接`MarketExecutor`利用に対する全体保証ではありません。

状態変更後の執行・observer・終端決済・報酬評価・観測生成で失敗または中断したepisodeは、成功したresetまでstepを拒否します。reset自体の失敗も同じです。外部callbackの二重実行や、返却されなかったrewardのまま次のbarへ進むことを防ぎます。状態変更前の不正actionは修正して再試行できます。失敗した会計や外部side effectを取り消す機能ではありません。

Directional PPOでは学習とdevelopment評価が同じbase execution設定を共有し、Datasetにあるborrowも両方で課します。過去のPPO実験は当時の実装へ固定された証拠であり、この修正後の学習経済へ自動的に読み替えません。

## 6. net returnからrewardを作る

### Directional terminal settlement

通常stepのrewardは約定・コスト反映後の区間returnから計算します。Directional PPOでは評価時のterminal FLATと経済endpointを合わせるため、最後のagent decision後にsettlement専用区間を予約します。agentが選んだactionをFLATへ上書きするのではなく、環境が外生的な`FLAT` proposalを同じhard riskと`MarketExecutor`へ1 barずつ流します。latency・capacity・partial fill・turnover制約も同じ状態機械で処理し、完全flatにならない残余はそのまま残します。

terminal transitionのrewardは、最後のagent intervalのlog returnにsettlement各intervalの実現log wealth changeを加算します。settlement barはagent stepではなくepisode末尾のterminal economic costとして1つのterminal transitionへ畳み込むため、settlement内部へPPOのdiscount factorを別途掛けません。これによりforced settlementをagent actionとして記録せず、実行済み区間の実現log wealth changeをterminal rewardへ含めます。settlement後も残った数量はmarkのまま無償で評価せず、同じ保守的な仮想exit cost（exit不能ならwrite-off）による負の対数収益`log1p(-exit_cost / equity)`を加算し、infoの`terminal_settlement_complete=False`で未決済を示します。これは実際の追加約定ではありません。標準化を使う場合も、統計fit範囲はagentが実際に観測するdecision rowsまでです。なおtrainingはper-symbol account、developmentはshared-cashであるため、cross-symbol accountingまで一致したという意味ではありません。

rewardは約定・コスト反映後の区間returnから計算します。

```text
reward = log1p(interval_net_return)
```

したがって、取引コストを無視したpolicy scoreを別経路で最大化しているわけではありません。

## 学習時と実行時で同じ観測契約を使う

`PPOIntentStrategy`の実行時は`StrategyObservation`を`_encode_observation`へ渡します。学習時の`PPOTradingEnv`は、Studyで選んだ同じObservation schemaの入力フィールドをデータセットから直接読み、`_encode_observation_fields`で符号化します。学習中は公開レコードの生成を省きますが、policyへ渡すベクトルの意味と順序は実行時と一致します。

```text
学習時: feature slices + availability + staleness + current intent/weight → _encode_observation_fields → PPO
実行時: StrategyObservation → _encode_observation → deterministic predict
```

学習時と実行時で観測schemaを変えないことが重要です。テストでは学習用fast pathの出力を`StrategyObservation`経由の符号化と比較しています。

## 不変条件

- policy inputはv2の5区分またはv3の6区分で、Study内では同じschemaを使う。
- unavailable/non-finite valueはそのままpolicyへ渡さない。
- fit-scope外symbol由来のdataset-global aggregateを初回policy inputへ入れない。
- PPO actionを直接P&L/rewardへ変換しない。
- hard riskと共通execution/accountingを必ず通す。
- 実行時も学習時と同じencoderを使う。

## まだ保証していないこと

Observation contractがcausalであることと、PPOが儲かることは別です。現行研究はPPO superiorityやproduction profitabilityを証明していません。

Opt-in conditional PPO software diagnosticは、fit後のpolicyを既存の `ppo_inference_bundle_v2` として保存して読み直し、held-outのdeterministic実行を記録します。execution observerは環境constructorで渡す任意callbackで、通常のPPO fitでは `None` のままです。診断時はpre-action observation、action、step info、各step後のBookState、execution eventを実行順のtraceへ保存し、policy bundleとtraceのidentityを再確認します。これはsoftware evidenceの整合性を示すもので、learnability、実データの収益性、G0-G3を示しません。過去fitに保存されていないpolicy bytesやtraceを後から復元する機能でもありません。
