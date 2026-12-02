## このページで答える問い

候補戦略を結果に合わせて何度も調整するのではなく、**一度に一つの変更要因だけを変え、結果を見る前に判断規則を固定する**にはどう進めるのか。

## 実験の状態遷移

```text
Studyを作る
    ↓
Baseline EvidenceSetを固定
    ↓
変更要因・仮説・判断ruleを事前登録
    ↓
Candidate EvidenceSetを1回生成
    ↓
CONTROLLED / INVALIDを検証
    ↓
raw evidenceから比較を再計算
    ↓
ACCEPT / KEEP / INCONCLUSIVEを決定
    ↓
研究終了時にWINNER / NO_WINNERとしてfreeze
```

途中でoperational failureが起きた場合は`FAILED`、一因子契約を破った場合は`INVALID`としてfail closedにします。 実験定義・検証・判定・失敗記録・Study freezeはそれぞれ対応するv1のみを受理し、未知のschema versionは拒否します。正常なv1の証拠は同じ内容とdigestを維持します。 読み取り時もschema名の評価より先にネイティブ文字列かを検証します。 検証記録の4つの参照digestはネイティブ文字列として検証します。 変更経路・違反記録も変更不能なtupleとネイティブ文字列に限定します。 WINNERの候補名はネイティブ文字列に限定し、不正な候補名によるfreezeの公開を防ぎます。

公式`StudyStore`のJSON読取は、同じStudyの公開処理とロックを共有し、公開未完了の証拠を完成済みとして読みません。直接ファイルを開く外部の読み手まで安全とする保証ではありません。 POSIXで既存のlockがある場合、読み手にlockへのwrite権限は不要です。専用publisherとworkerのOS権限を分離する配備では、trusted writerがlockと公開先を事前に管理します。実際の配備の権限分離や直接readerの一時可視性をこの検査だけで保証しません。 ステージングに予期しない既存ファイルがあれば公開を拒否します。POSIXではbuilder完了時とrename直後のファイル一覧・SHA-256も照合し、その間に混入・改変が見つかれば退避します。外部の変更可能なファイルに繋がる共有ハードリンクも拒否します。ただし公開直後の直接readや同一UIDによる検証後の改変は防げず、完全なfilesystem-level保証・実験実行認可ではありません。
ディレクトリの同期付き公開はLinuxで明示指定した場合に限り、事前に永続化された絶対rootの直下へ、ファイル・子ディレクトリ・公開前ステージを同期してから非置換renameし、公開内容の再照合後にrootも同期します。rename前の同期失敗は公開を中止し、rename後の同期失敗は公開済みの可能性があるため削除や自動再試行を行わず調査します。物理的な電源断耐性やrootの作成時の永続化までを保証しません。
JSON証拠の一度限りの公開では、Linuxで開いた元ファイルを保持してリンクし、処理中にステージング名が他のファイルへ替わっても誤ってそのファイルを消さないようにします。ただし同じ権限を持つ外部プロセスのあらゆる同時書込みまで防ぐものではありません。
将来用の1MiB以下のJSON証拠公開では、呼び出し元の入れ子の値を一度だけ変更不能なsnapshotにして検証と公開の双方に使います。公開直前に元の値が変更されても、検証していない内容が書き込まれたり、サイズ上限を超えたファイルが公開されたりしないようにします。これは外部による公開後の改変防止や研究の実行認可ではありません。

すでに消費済みとprovenanceで確認できるdevelopment入力はTier Dとして扱います。Tierは自動判定ではなく、Dataset全体とscopeの消費をprovenanceから確認します。確認できれば、同じ科学的parametersでのdeterministic reconstruction/evaluation、通常のtest/debug、harness error後のtechnical retryを行えます。wrapperやharnessの不備だけで消費済みデータを永久retireしません。各attemptにDataset manifestとNPZのSHA-256、scope、exact code HEAD、run recipe/parametersを記録し、成功outputにはfinal output SHA-256を加えます。失敗attemptもparametersとlogsを含めてappend-onlyで残します。これは技術作業の再試行であり、scientific `FAILED` / `INVALID`を消したり、結果を見て候補や採用ruleを変えたりするものではありません。

unused/final/sealed、既消費と未使用が混ざるscope、または消費済みだと立証できない入力はTier Uです。従来のauthorization・candidate freeze・one-shot controlsを維持し、Tier Dへ自動変更しません。

新しい経済仮説やobservation、risk、execution semanticsを変えるStudyでは、結果を作る前にG0-G2の問い・機構・反証条件を固定し、freshなresult-blind AI reviewと独立oracleを通します。G3のevidence検証はこの前提審査の代わりになりません。条件が未確立の間はStudyPlanの準備までに留め、baselineやcandidateの経済結果は生成しません。

現行のStudy CLIは、外部reviewやoracleの完了を認証する自動gateを持ちません。G0-G2が閉じる前に経済実験を始めないことは、実行者が守るrelease prerequisiteです。

## 1. Studyを作る

Studyは、Dataset、baseline config、PPO seed方針、変更を許すControlled Factor、実験budgetなどの研究authorityを固定します。

現行のcanonical StudyではRidge / LightGBMの予測期間も24時間に固定されます。Run Coreでsigned `datetime64[ns]`に収まる別の正の時間数（最大2,562,047時間）を指定できるようになっても、それだけではStudyの比較factorや24時間対72時間の研究設計にはなりません。

final evaluationへ進める一般の新規Studyでは、execution economics、unused window、`StudyResearchContext`をbootstrap config v4へ事前登録し、context-bound StudyPlan v3へ固定します。PPO保有期間protocolはbootstrap config v5とStudyPlan v5を使い、protocolと明示baseline/riskも同じ事前登録へbindします。historical StudyPlan v1/v2へ後からfinal windowやcontextを追加することはしません。final startはdevelopment Datasetに含まれる最後のtimestampと申告済みconsumed-evidence scopeの両方より後でなければならず、Datasetには既に存在するがreplayでは未使用だった期間をfinalへ読み替えません。

後続Experimentが勝手に別Datasetや別execution条件へ移動できないようにします。

### PPOの中期保有期間を比較する場合

`ppo_holding_duration_v1`は、同じDataset・評価期間・費用・資金・リスク条件で、Observation v3を使うH=0 PPOと72 / 168 / 336 / 504本の1時間bar（3 / 7 / 14 / 21日）を比較します。5 seedと4つの保有期間を先にStudyPlanへ固定し、4期間すべて登録するまでcandidateを実行しません。各symbolは独立口座として採点し、StudyPlanには次のselection rule全体を結果前に保存します。

- H=0と全candidateのseed × symbol口座が終端決済後にフラットで、未約定注文がなく、各口座の実現最大DDが20%以下。
- seedごとにsymbolのafter-cost total returnを等重み平均し、その5 seedの中央値をprimary scoreとする。
- 同じseed内でH=0との差をsymbol平均してから5 seedの中央値を取り、正の場合にeligibleとする。
- eligibleの中でprimary score最大を選び、同点は短い期間。eligibleなしは`NO_WINNER`。

絶対returnが正かどうかはこのrelative development screenの追加条件にしません。4候補の選定は利益証明ではなく、winner候補にも別のone-shot sealed unused-future評価が必要です。現在の実装はこの事前設計とテストを整備中で、これらの期間のPPO学習・経済replay結果はまだありません。

### 共通資金ポートフォリオで評価する新protocol

`ppo_shared_cash_holding_duration_v2`は5 seedごとに全symbolを一つの100,000 USDT口座で評価し、銘柄平均でなくportfolio return/DDを使います。H=0と候補が終端flat・残注文なし・DD 20%以下で、H=0比のseed中央値が正の場合だけ候補に残します。scoreはportfolio returnのseed中央値、同点なら短い保有期間です。 完了証拠を保存するときは、表示用floatがゼロでもexact数量が残っていれば公開を拒否します。shared-cashの読取もcanonicalなexactゼロを要求します。旧per-symbol artifactにはexact数量の全情報がなく、読取だけで復元はできません。

PPO trainingはsingle-symbolのままで、この比較はそのpolicyを共通資金へ適用した挙動を測ります。価格gapで実現DDが20%を超える可能性があり、fresh review・学習・検証・unused-period評価まで利益性は未確認です。

## 2. Baseline EvidenceSetを固定する

複数seedのCandidate Runをまとめ、baseline fingerprintを変更不能なevidenceとして残します。

candidateの比較対象は、このreachable lineage上のbaselineです。

## 3. 結果を見る前にExperimentを事前登録する

少なくとも次をcandidate実行より前に固定します。

- 仮説
- Controlled Factor
- candidate config
- baseline evidence binding
- formal target
- ACCEPT / KEEP / INCONCLUSIVEの判断rule

この段階ではcandidate returnを見ません。

PPO training layoutの比較では、`ppo_training_layout`と`ppo_rollout_steps_per_env`の組だけをControlled Factorとして変えます。SB3はwhole rollout単位で学習するため、requested timestep数だけでは公平な比較になりません。candidate evidenceに実際のtransition数を保存し、両条件で揃えて比べます。

`FORECAST_SWITCH_COST`はRidge / LightGBMだけの一因子です。共通の24時間先log-return予測を保ち、`forecast_switch_cost=null`（従来通り）と片道simple-return費用proxy（5bpのfee + 2bpのspread = `0.0007`）を明示的に区別します。`resolved_run_config_v7`と結果`lean_candidate_result_v10`はこの差をdigestへ記録します。意図の切替判定と実際の約定feeは別の責務です。

結果を見る前のG0では「コスト制御に利益改善の証拠はまだない」とします。G1ではRidge / LightGBM以外を変更しないことを固定し、G2ではentry・exit・reversal、等号で変更しない厳密条件、log/simple単位換算、無効値の拒否、PPO・rules・controlsのraw returns不変を人工データで検証します。旧ridge-only研究の数字は単位修正後の効果ではありません。このsoftware整備だけでは新しい経済実験やunused/final評価、実売買を認可しません。

## 4. Candidate EvidenceSetを生成する

同じStudy authorityの下でcandidateを実行します。候補だけ別のexecution accountingや別の評価期間へ切り替えません。

## 5. 一因子だけ変わったか検証する

`verify_controlled_delta`等の検証で、宣言したfactor以外の差分が混入していないことを確認します。

影響しないはずのstrategyについてraw returnsが変わっていないかも重要な反証です。

## 6. 生のreturnsから比較する

persist済みsummaryだけを信用せず、必要なfactor effect、total return、turnover、cost等をraw evidenceから独立再計算できるようにします。

## 7. 事前登録ruleで判断する

結果を見た後に「今回はこの指標なら勝ち」とruleを変えません。

```text
pre-registered evidence
        ↓
formal decision rule
        ↓
ACCEPT_CANDIDATE / KEEP_BASELINE / INCONCLUSIVE
```

side effectは開示しますが、formal targetを書き換える理由にはしません。

## 8. Studyをfreezeする

実験budgetを使い終え、未完了Experimentがなくなった段階でStudyをfreezeします。WINNERを選ぶ場合は、ACCEPT_CANDIDATEとして正当に到達したevidenceだけが候補です。

freeze後もControlled Experiment Loop自身はunused futureへ触れません。結果前にunused windowをbindしたStudyPlan v3またはPPO保有期間用v5がWINNERになった場合だけ、別の `evaluation.final_test` 境界がStudyPlan・StudyFreeze・winner evidence・winner strategy・その事前登録windowをone-shot authorizationへbindします。authorization時に別windowへ差し替えることはできません。このauthorizationはfinal Datasetを取得せず、P&Lも計算しません。実際にunused futureを開く処理はさらに別のfuture consumerの責務です。

## FAILUREとINVALID

| 状態 | 意味 |
| --- | --- |
| `FAILED` | candidate evidence完成前のoperational failure。都合の良いrerunへ silently置き換えない |
| `INVALID` | 宣言したControlled Factor以外が変わる等、比較契約そのものが壊れた |

どちらも利益結果として解釈しません。

Tier Dのtechnical retryは失敗attemptをappend-onlyで残し、同じ科学的parametersでの技術的再構成に限ります。元のscientific failureや結果、事前登録した採用基準を置き換えません。

## Overfittingを防ぐ不変条件

- 一度に変えるfactorは一つ。
- candidate result前に仮説とdecision ruleを固定する。
- candidateだけDataset / scope / economicsを変えない。
- scientific failureを別runで都合よく置換しない。Tier D technical retryは同じparametersで行い、全attemptを記録する。
- raw evidenceとprovenanceを保持する。
- final-eligibleなStudyではunused window自体をdevelopment resultより前に固定する。
- winner判断後までsealed unused-futureを開けない。
- WINNER後もauthorization発行とfinal Dataset/P&L実行を同じ機能へまとめない。

## 実験がGreenでもproduction認可ではない

Controlled Experimentで候補をacceptできても、それはdevelopment条件内での研究判断です。unused future data、execution stress、account-specific economics、capacity、live authorizationは別ゲートです。
