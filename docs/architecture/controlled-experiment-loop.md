# Controlled Experiment Loop

## 結論

`trade_rl.evaluation.experiments` は、developmentデータ上の反復研究を **Study → Experiment → EvidenceSet → verification → comparison → decision → freeze** のappend-only state machineとして管理する。単一Runの計算は `evaluation/runs` が担当し、StudyはそのRun Coreを再利用してevidenceを自ら生成する。

このsubsystemはdevelopment専用であり、sealed unused-future / final authorizationを開かない。Studyを `WINNER` または `NO_WINNER` にfreezeした後のfinal評価は別subsystemの責務である。

## Research assurance prerequisite

このstate machineは、研究問題やmechanismそのものを正しいと仮定してよい理由を単独では提供しない。新しい経済仮説、data availability semantics、capital model、observation/action/reward contract、risk、execution/accounting semanticsを変更するStudyでは、economic resultを確認する前に [research assurance contract](research-assurance.md) の **G0-G2** をresult-blindに定義・反証する。

- G0でobjective、economic hypothesis、causal story、falsifier、what this cannot proveを明示する。
- G1でtraining/evaluationを含むMechanism Contractを固定し、account/observation/action/reward/risk/execution/clockの意味不一致を隠さない。
- G2でsemantic invariant、Counterexample、independent oracle、Known limitationsを用意する。
- **AI semantic review is mandatory**。G0-G2 packetをeconomic result valuesから隔離し、fresh/read-only AI adversarial reviewerへ渡してpremise、mechanism mismatch、missing oracle、claim downgradeを反証させる。新規・変更mechanismについてAI reviewが未実施、result-blindでない、またはG0/G1に未解決の`FAIL` / 必要な`NOT ESTABLISHED`がある間は **G4 authorization is blocked**。`create_study`等のresult-blind preparationは行えても、`run_baseline` / `run_experiment`等のeconomic result生成へ進まない。AIの肯定だけでmachine evidenceを代替しない。

G0-G2はStudyのcaller-writable status fieldではない。現時点でStudy workflowには外部reviewを認証するimport/gateがなく、`record_study_assurance_review`や`assurance-review.json`による自己申告も受け付けない。したがって、G0-G2を閉じる独立reviewとoracle checksは実行者が守るrelease prerequisiteであり、これらが閉じる前に`run_baseline` / `run_experiment`を呼び出してはならない。将来自動gateを追加する場合は、投稿者が選ぶboolやURLではなく、信頼済みのexact-Study evidenceに結び付いたreview provenanceを検証する。

`verify_experiment` はcontrolled factor、Study-fixed field、identity/provenance等のG3 evidence validityを厳密に検証するが、G0-G2の代替ではない。G0-G2がFAILまたはNOT ESTABLISHEDのmechanismを、development P&Lが良いことだけで有効化しない。既存のimmutable Study artifactは遡及変更せず、新しいassurance requirementがStudy-fixed semanticsへ影響する場合は新しいStudy/lineageで扱う。

## Responsibility boundary

```text
evaluation/runs
  config resolution
  one candidate-suite execution
  implementation/runtime/context provenance
  immutable Run artifact
        ↑
evaluation/experiments
  Study contract and seed policy
  multi-seed EvidenceSet
  one-factor delta verification
  paired/seed analysis
  lineage, budget, FAILED/INVALID terminals
  WINNER/NO_WINNER freeze
        ↑
evaluation/experiments/bootstrap
  canonical development source preparation
  canonical dataset publication
  immutable StudyPlan creation
```

`evaluation/runs -> evaluation/experiments` の逆依存は禁止する。`evaluation/experiments` からsealed final-test authorizationへ依存してはならない。frozen WINNERの後にunused-futureを開く資格は、逆向きのread-only consumerである [`evaluation/final_test`](final-evaluation-authorization.md) が別rootへone-shotで発行する。新規final-eligible research lineは結果前にwindowと `StudyResearchContext` をbindしたStudyPlan v3を正本とする。historical StudyPlan v2は当時のpreregistered final-window authorityとしてread/authorization互換を維持し、legacy v1 Planへauthorization用windowを後付けしない。Controlled Experiment側へauthorization mutationを追加しない。

`evaluation/experiments` 内部では、`codec.py` がpersisted payloadのdecode/semantic identity、`inspection.py` がread-only filesystem reconstructionとtamper validation、`workflow.py` がmutation commandを所有する。read sideからmutation workflowへの逆依存は作らない。既存の `workflow.StudySnapshot` / `workflow.inspect_study` は明示export契約としてinspection ownerの同一objectをre-exportする。

## Prospective-only write-once JSON evidence publication

`tools.prospective_evidence_publication.publish_json_evidence_once(root=...,
name=..., payload=...)` は**将来の別途認可された研究のみ**が使う、
最大1 MiBのcanonical JSON公開APIである。既存の
`trade_rl.evaluation.experiments.store.StudyStore.publish_json_once`を再利用し、
同一directory capability上でstagingと排他的hard-link公開を実施する。
`path.exists()`から`write_text()`するチェック→書込み競争を新たに作らず、
既存ファイル・dangling symlink・不正なparent・同時publisherをfail-closedで
拒否する。descriptor-relative nofollowを使えないportable fallbackでは、
parentの同時置換に対するatomicな保護は保証しない。
自由形式pathのauthorityは追加せず、出力名は小文字の単一
`*.json` leafのみ受け付ける。

入力は予約・directory生成前にdeep-immutable JSON値へ一度だけ固定し、
**検証時と公開時の両canonical JSON serializerが同一snapshotを使う**。
呼出元がその後で元のmappingやネストしたlistを変更しても、公開bytes・sizeの
根拠は変わらない。非有限値やunsupported type、1 MiB超を拒否する。
成功した公開後には別のdescriptor-safe
readbackでsize・SHA-256の完全一致を検証し、
`PublishedJsonEvidence(path, sha256, size_bytes)`を返す。公開後の読戻しが
失敗した場合、既にcommit済みかもしれないため
`PublishedArtifactCleanupError`で**retryせず現物を調査**させる。
研究runとposterior scoringの可否・外部の認証・署名・全試行保全・
他者による事後のファイル改変までは証明しない。
ファイルmodeはcaller umask/StudyStoreに従い、秘密情報の私有化を保証しない。

特に[agy CLEAN_ALL forward v1](https://github.com/shuntatsu/trade_rl/pull/1327)の
INTERIM_Aは既に実施記録があり、既存の`tools/agy_clean_all_forward.py`の
`_write_once`、同プロトコルdigest、過去の結果・ラベルをこの追加APIで
**遡及修正・再生成・再評価しない**。新しい結果経路に採用するには、
別途の事前登録・独立研究審査・オーナーG4認可が必要である。
このコードの合成成功はFS1/unused/final data利用やライブ注文を許可しない。


## Product-wallet seed Study

The opt-in `evaluation/experiments/hyperliquid_study.py` adds a separate development-software contract for the published Hyperliquid cash/PPO comparison. It is not the canonical Binance acquisition bootstrap, existing holding-duration/four-family Study protocol, or a final-eligible economic research line. A caller supplies a result-blind external plan pin, the native StudyResearchContext, one common published comparison template, full PPO training controls, 2–32 unique ascending registered PPO seeds and distinct already-published bundle digests, and explicit bootstrap count/seed/block length. All seed-specific comparison plans change only the declared PPO seed and its pinned bundle; reset seed, optimizer controls, rule/config/grid, training/evaluation input windows and fitted-feature mode are common. The template's first bundle and seed must match the roster. This is a cohort of existing training artifacts, not proof that seed selection or model training was preregistered before any results were observed.

Preparation verifies M2 implementation/runtime provenance, independently pinned published training/evaluation Datasets and tapes, training-only fitted features when selected, every registered v2 training manifest/config, replayed training journal, actual optimizer-lineage joins and exact checkpoint bytes. `verify_hyperliquid_ppo_bundle_inputs` does not deserialize the checkpoint, run an evaluation actor, fit a new PPO, select a winner or certify the inner checkpoint architecture. The actual loader revalidates the registered training config and the same inputs before deserialization. The existing raw/unregistered comparison plan and bundle APIs retain their semantics. Publish plan.json exclusively under the descriptor-bound StudyStore parent and mutation lock. No evaluation or automatic retry is part of preparation.

An explicitly invoked run rechecks all inputs, records started.json under the StudyStore lock, evaluates every registered seed via the existing common product comparison, and exclusively publishes each canonical seeds/<zero-padded-seed>.json. Require identical cash baseline receipts for all seeds and zero cash reward at every event. Unexpected exceptions retain the committed prefix and started/failure record, with no completed summary and no rerun of that started attempt. A later seed's invalid endpoint does not discard that outcome or other registered seeds. The terminal result retains the complete seed roster, per-arm result digests, outcome flags and exact equity rewards; summary.json commits the derived aggregate. Verification is read-only under the StudyStore publication gate, checks the exact member/seed roster and externally pinned plan/summary, and recomputes every comparison and aggregate before accepting exact canonical bytes. This does not acquire sealed data or create an Experiment decision/freeze.

Statistical sampling flattens the existing native event receipts, including all reserved terminal events, rather than mixing actor steps of different durations. Require exact tape-event order/digests, receipt/terminal identity and fixed-capital reward/quote-delta reconciliation. Aggregate exact median total reward and worst registered seed only when all endpoints cover the full window and settle; do not discard debt, floor rewards, invent a return after early termination, or treat negative equity as a valid compounded/log return. A distinct statistic is the mean of the per-event medians across the complete seed cohort. For equal-duration events with at least two declared blocks, reuse moving_block_mean_test on that fixed-capital series (cash is zero), with bounded work and explicit block length; otherwise withhold the bootstrap result. If any endpoint is invalid, withhold cohort aggregate and bootstrap while retaining the individual outcomes. This descriptive bootstrap is not a claim of IID seeds, independent periods, statistical significance after search, profitability, or authorization. The v2 bundle records actual optimizer/sample joins; independent gradient/state reproduction and final-test integration remain separate. The following development-only registry composes these cohort Study artifacts without changing their schemas.

### Generic owned-collateral paired seed Study

The separate opt-in `evaluation/experiments/multi_collateral_study.py` composes the native published multi-collateral comparison and existing StudyStore publication gates. A caller pins a development-software plan, StudyResearchContext, common comparison template and ascending 2–32 registered PPO seeds with distinct existing bundle digests. Only PPO seed and matching bundle identity change between comparisons; optimizer and reset controls, exact initial inventory, policy, risk/action/feature schema, input windows, implementation/runtime pins and bounded bootstrap parameters are shared. This is registration of existing fits, not pre-training result-blind enrollment or permission for economic research.

Preparation rechecks provenance, published Dataset/tape/policy and training-only feature fit, verifies every registered bundle and exact training config without checkpoint deserialization, and exclusively commits plan.json. Under the existing mutation lock, one explicit run rechecks the complete roster, commits started.json, replays every registered comparison, and publishes canonical per-seed evidence and summary. Retain the completed prefix and failed.json on unexpected failure, prohibit rerunning an already started attempt, and preserve all invalid-endpoint outcomes. Read-only verification checks exact member roster and trusted plan/summary digests, regenerates every comparison and summary, and requires byte equality. No final or unused-data authorization.

`multi_collateral_study_samples.py` independently regenerates the native episode from action codes and checks every canonical step receipt, endpoint and exact capital/reward reconciliation. Each observed interval ends at a pinned event; collateral conversions at that row (including partial conversions, fees, spread and final-row sales) belong to that interval, not a synthetic extra event. All intervals sum to the endpoint change divided by original gross marked capital. Both arms keep the same owned collateral and native terminal conversion policy; the flat-derivative baseline can gain or lose value and its complete replay must match across seeds. Candidate-minus-baseline event increments and total effects use exact fractions. Only when every arm settles at the full window report median candidate reward, median paired total effect, worst registered seed and mean of the per-event median paired increments. For a regular clock and at least two declared blocks, use the existing bounded moving-block mean test on those paired increments; otherwise no bootstrap. Incomplete baseline or candidate endpoints retain evidence without comparison aggregation. This is descriptive, not a calibrated profitability claim, independent gradient reconstruction, independent seed/period inference, controlled Experiment/freeze, or authorization.

The v2 multi-collateral Study summary retains the full environment-bound flat derivative baseline digest and additionally records a financial path digest committing the verified action codes, native step receipt digests, terminal state, exact endpoint window, equity/reward and settlement flag. It excludes the Gym environment digest, which can legitimately change with the fitted-feature mode. Earlier v1 local summaries remain historical evidence of their original source; replay of the v2 contract requires a fresh v2 Study artifact on the current implementation rather than rewriting old evidence.

## Product-wallet controlled Experiment and development freeze

`evaluation/experiments/hyperliquid_experiment_contract.py` defines the native product research plan, controlled-factor projection, registered trial identity and exact paired seed comparison. `hyperliquid_experiment.py` composes the existing product seed Study and StudyStore rather than training a second model, simulating a second account, or decoding a legacy four-family result. The plan pins an already completed baseline cohort and its externally supplied summary digest, a research question, allowed factor roster, a maximum of 1–16 experiments, and an exact nonnegative minimum paired gain. This is a separate development-software protocol; it does not claim the original model fits were preregistered before their results were known.

Only three existing ControlledFactor names are admitted with explicit product semantics: FEATURE_SET toggles the full fitted-feature observation mode; PPO_TRAINING_BUDGET changes only total_timesteps; PPO_TRAINING_LAYOUT changes n_steps and/or batch_size while retaining the other training controls. All source artifact/tape identities, evaluation windows, rules/account/risk/grid, seed roster, reset seed, research context, implementation/runtime and bootstrap declarations must remain fixed. Candidate bundle identities are distinct across the complete history; repeated configurations are refused. Every trial changes its permitted factor relative to the current accepted incumbent, not an arbitrary earlier result. Acceptance requires full-window settled endpoints for both cohorts, strictly positive terminal equity for every candidate seed, exact median paired fixed-capital reward gain strictly above the registered threshold, and a strictly higher candidate cohort median. Otherwise retain the incumbent, or mark incomplete endpoints INCONCLUSIVE without aggregating incomparable returns. There is no adaptive p-value or significance claim.

The caller retains native plan/definition objects, original artifact paths and an external history digest after every mutation. `create_hyperliquid_research` replay-verifies the baseline before exclusively publishing plan.json. `register_hyperliquid_experiment` verifies the full prior pinned history and holds the candidate Study's read gate while checking its prepared-only plan and all bundle inputs (no policy deserialization or candidate evaluation). Publish the immutable definition before explicitly calling the existing run_hyperliquid_study on that candidate. `decide_hyperliquid_experiment` requires a separately pinned candidate summary, reruns the existing verifier and publishes a deterministic outcome containing the exact paired seed effects and incumbent/candidate identities. Only one pending trial is allowed. `record_hyperliquid_experiment_failure` requires a started, incomplete child; it records the failure marker and committed seed-prefix digests without treating them as verified results. An interrupted child may be terminally recorded, not retried. Failure and inconclusive outcomes consume budget, are never silently discarded, and block a selected result at freeze.

The parent uses StudyStore's exclusive publication/read and mutation gates and a descriptor-pinned root. Require disjoint parent, child and source paths and distinct lock identities. The exact bounded member roster and canonical definition/outcome bytes are checked against the external history pin before replay; predecessor/accepted-incumbent references and all decisions are recomputed from the original evidence. Recheck metadata digests, roster and lock identity after replay and before publication. Inputs remain externally pinned, not copied; caller-managed stable paths, trusted history pins and cooperating writers are still required. No filesystem protocol here authenticates a malicious caller or guarantees resistance to every non-cooperating concurrent mutation.

`freeze_hyperliquid_research` requires at least one registered trial and all registered trials terminal, and records every outcome digest, actual budget usage and a selected development candidate only if a candidate was accepted and no failure/inconclusive outcome occurred. Explicit early stopping within the registered maximum is permitted, not evidence of an exhaustive search. `verify_hyperliquid_research_freeze` read-only replays the original cohorts and checks the complete canonical history and externally pinned freeze bytes. This distinct freeze schema always sets final_evaluation_authorized=false, cannot be decoded as a legacy StudyFreeze, does not designate a production winner, and never grants access to sealed/unused data or live/economic runs. Independent numerical gradient reproduction, pre-training result-blind cohort registration and separate research-assurance/final-test authorization remain open.

### Generic owned-collateral controlled Experiment and development freeze

`evaluation/experiments/multi_collateral_experiment_contract.py` and `multi_collateral_experiment.py` compose the same native published comparison/paired seed Study with the existing StudyStore mutation and publication-read gates. The bounded parent plan pins a completed replay-verified baseline cohort and its external summary digest, research question, allowed factors, at most 16 experiments and exact nonnegative minimum paired improvement. Registration preserves every economic, Dataset/tape/policy, risk, action, seed, research-context, runtime and bootstrap declaration, permitting only the declared FEATURE_SET, PPO_TRAINING_BUDGET or PPO_TRAINING_LAYOUT control change. All trial bundle identities and controlled configurations must be new across the history; only one pending child is allowed. The candidate child must be prepared and not started, checked while its read gate is held. This is a development-software registry of existing fits, not proof of preregistration before training.

Decisions verify the original child Studies and compare the v2 common flat-derivative financial path digest, reward and settlement flag, which must match across cohorts even when raw and fitted Gym observation identities differ. Verify every seed's exact candidate-minus-flat delta. Because the flat financial baseline is identical, the candidate-minus-incumbent seed effect is exactly the difference of those paired deltas. Accept only when both cohorts cover and settle the full window, every candidate terminal equity is strictly positive, median paired gain strictly exceeds the threshold, and candidate median reward strictly exceeds incumbent median reward. An incomplete endpoint produces no paired selection statistic. Complete non-improvement retains the incumbent. A failure records the exact committed child prefix without scoring it.

The parent checks external plan/history pins, disjoint source/child/parent paths and lock identities, exact bounded member roster, and unchanged metadata across child verification and exclusive publication. Freeze requires at least one registered terminal trial with no pending child. Every failure or inconclusive outcome blocks development selection even after later improvement. Read-only verification reconstructs the complete history and frozen bytes from original pinned inputs. The distinct freeze schema sets final_evaluation_authorized=false and cannot be decoded as a legacy StudyFreeze. No automatic fit, retry, sealed/unused data access, economic authorization or production model designation is introduced.

## Canonical M2 bootstrap preparation

Canonical M2 bootstrapは、real-data development Studyを開始できる状態までを一度だけ構築するpreparation-only boundaryである。公開入口は `CanonicalM2BootstrapConfig`、`CanonicalM2BootstrapResult`、`bootstrap_canonical_m2_study`、`inspect_canonical_m2_bootstrap` の4つに限定する。

`bootstrap_canonical_m2_study` は次の順序を固定する。

1. strict JSON configを読み、Binance USD-M、symbol roster、base/feature timeframe、data range、baseline config、uniqueかつcanonical昇順の`ppo_seeds`、allowed factor、experiment budget、bootstrap seed/countを事前登録する。baseline側に別の`ppo_seed` authorityは持たず、`ppo_seeds[0]`だけをbaseline seedへ注入する。一般のfinal-eligibleな新規research lineでは `canonical_m2_bootstrap_config_v4` を使い、execution economics、final window、`StudyResearchContext`を固定する。従来のPPO保有期間protocolは `canonical_m2_bootstrap_config_v5` / `controlled_study_plan_v5` を使い、独立per-symbol accountの選定 semanticsを維持する。共通資金ポートフォリオで選定する新protocolは `canonical_m2_bootstrap_config_v6` / `controlled_study_plan_v6` を使い、protocol、Observation / minimum-hold / terminal settlement / risk、final window、`StudyResearchContext`を一体で固定する。historical v1-v5 config / Planは既存artifactのread/inspection semanticsを維持する。
2. Binance exchange-infoのraw bytesと、そのsource URI・retrieval time・SHA-256をfreezeする。
3. pre-registrationから決まる`vision-plan.json`をprimary source planとして固定する。primary monthly kline archiveのtimestamp coverageに欠損がある場合だけ、欠損UTC dayのofficial daily archiveをdeterministic repairとして取得し、`vision-resolution.json`へsymbol/timeframe・missing open timestamp・repair URLを記録する。repair判断にprice/return/P&Lを使わず、補間・synthetic OHLC・REST kline repairは禁止する。primary + repairの実使用raw archiveをURL・SHA-256・sizeのordered rosterとしてfreezeする。
4. source同期後はmarket-data transportを`allow_network=False`で再構成し、dataset buildをcache-onlyへ切る。cache missやREST fallbackによるnetwork accessは失敗とする。
5. frozen metadataとVision evidenceだけからcanonical `MarketDataset`をbuildし、filesystem dataset artifactとしてpublish・reload・identity検証する。
6. 既存Run resolverでbaseline configをdatasetへ解決し、既存`create_study()`だけをStudyPlan authorityとして使う。
7. implementation/runtime provenanceをbootstrap開始時とStudyPlan作成後・終了時に照合し、driftがあればpublishしない。
8. config、primary Vision plan、resolved Vision repair、raw source roster、dataset id/schema/digest、StudyPlan digest、implementation/runtime provenanceを`bootstrap-manifest.json`へbindする。新規writerは`canonical_m2_bootstrap_manifest_v2`を出力し`vision_resolution_digest`を含める。legacy v1 readerはprimary-only artifactだけを明示的に維持し、v1へresolution fileを後付けしたschema混同は拒否する。
9. complete rootをstaging directory内で検証した後、最後のrename一回だけでfinal outputをpublishする。

`max_experiments` は後段の `StudyPlan` と同じ **1〜9,999** の上限を、JSON loaderと直接constructorの両方でsource acquisitionより前に検証する。10,000以上は源データを取得せず拒否する。

source rangeおよびfinal windowの全UTC日時は、JSON loaderと直接constructorで、元のmicrosecond精度からsigned nanosecond範囲へlosslessに変換できることを先に検証する。範囲外の日時をwrapした比較値として受理せず、JSON日時本体・timezone offsetの非zeroなsub-microsecond桁や、parserが消すfractional offsetも拒否する。正確に表現できるUTC等価なoffsetと余分なzero桁の正規化・既存のnative clock alignment・正当な設定のdigestは維持する。既に呼出し前に丸められたPython datetimeから元の文字列の精度を復元することはできない。

Canonical bootstrapの設定JSON、Vision plan/resolution JSON、bootstrap manifest JSONのreaderは、`Path.is_file()`後にpath名から`read_text()`し直さず、共通`open_regular_binary`による確認済みregular-file descriptorから得たbyte列だけをUTF-8 decode / JSON parseする。POSIXで`O_NOFOLLOW`とdescriptor-relative directory traversalが利用できる場合、leafまたはancestorのsymlink差し替えを拒否する。portable fallbackでは静的symlink/junctionを拒否するが、同時差し替えへのatomic保護は保証しない。bootstrapのreader、StudyStoreのcommit済みJSON reader、EvidenceSet manifest readerは共通の `read_regular_file_snapshot` を使い、open前のno-follow stat、open直後・read後のdescriptor stat、read後のpath statについてregular file・device/inode・size・mtime/ctimeの一致と取得byte数をJSON decode前に照合する。通常ファイルへの差替え・消失・観測されたin-place変更は拒否する。共通readerはopen/read中のsymlink・directory種別不一致をregular-file error、消失をchanged-during-read error、その他のI/O失敗をcould-not-be-read errorとして拒否し、JSON構文・UTF-8 decode失敗と区別する。 JSON objectの同名memberはroot/nestedを問わず、escape展開後の名前で拒否する（同値の重複も含む）。後勝ちparseによって異なる入力bytesを同一のconfig/evidence identityとして受理しない。正当な既存schema・digestは不変。これは時点間の整合性検査であってatomic transactionや外部認証ではない。読込量は検査済みsize+1 byteまでとし、非bufferedのdescriptor読取を最大1 MiBずつ行って先読みを防止する。読取中の増大やshort/long chunkをdecode前に拒否する。EvidenceSetのmanifest事前検査・root/runs列挙・各Run読込で発生したfilesystem I/O errorも元のcauseを保持して `ArtifactIntegrityError` に分類し、symlink・roster・JSONの既存拒否条件を維持する。M2のbootstrap設定・Vision plan/resolution・bootstrap manifest・Study JSON・EvidenceSet manifestは、実際のUTF-8 wire bytes（既存の改行を含む）について1 fileあたり64 MiB（67,108,864 bytes）を上限とする。初期statで上限超過を検出した場合はfileをopenせず拒否し、open後のidentity/size照合とsize+1 byteの読込上限も維持する。これらのpublisherは同じbyte上限を公開前に確認し、対応readerが容量超過で拒否する新規artifactを正式公開しない。既存の正常なwire形式・digestは変更しないが、上限超過の旧artifactは拒否する（既存artifactの容量調査・再書込みを行ったことを意味しない）。binary dataset/model、Run内の別契約のartifact、encode/decode後の総memory、全artifact graphの累積byte上限・atomic snapshot、非協調的writerに対するmutation lockの独立した保証は含めない。

公開`CanonicalM2BootstrapConfig`はJSON loader経由だけでなく直接constructorでも同じcanonical validationを強制する。output parentはsymlink経由を拒否する。dataset publication後は、事前登録したsource rangeに対するexact timestamp coverageと、登録済みfit symbol scopeに実際のcausal training rowが存在することを確認してからStudyPlanを作る。final staging graphを完全検証した**後**に終了時provenanceを取得・開始時と照合し、その後はResultを事前構築してrenameだけを行う。rename後にnetwork、inspection、hash再計算など失敗し得る処理を置かない。

このbootstrapは**baselineは実行しない**。`run_baseline`、Experiment定義/実行、winner選択、`freeze_study`、sealed unused-future / final authorizationはbootstrap責務ではない。成功直後の`study/`は`plan.json`と同期primitiveだけを持ち、baseline evidenceは存在しない。

```text
<bootstrap>/
  bootstrap.json
  bootstrap-manifest.json
  source/
    vision-plan.json
    vision-resolution.json
    vision-cache/**
    exchange-info/{exchange-info.raw.json,manifest.json}
  dataset/{manifest.json,arrays.npz}
  study/{plan.json,.mutation.lock}
```

`inspect_canonical_m2_bootstrap` はnetworkを使わず、保存済みconfig、primary plan、primary raw bytesから再導出したtimestamp gap、resolved daily repair、primary + repair raw-source roster、dataset artifact、StudyPlan、bootstrap manifestの相互参照を再構築して検証する。保存済み`vision-resolution.json`を盲信せずprimary bytesからrepair URLを再計算する。repair overlapはnormalized open timestamp・OHLC・quote volumeがprimaryと一致する場合だけ許し、primaryをauthorityとして1 rowへcollapseする。不一致、repair後のmissing/duplicate/irregular clock、repair raw bytes/sidecar tamperはfail-closedにする。raw archiveとsidecarを同時に書き換えた場合でも、bootstrap manifestにfreezeされたraw-source rosterとの不一致で拒否する。

## Frozen Study contract

`StudyPlan` は少なくとも次をdigestへbindする。

- canonical dataset identity / artifact schema / artifact digest / symbol roster
- baseline resolved semantic config
- 2個以上のunique non-negative `ppo_seeds`
- allowed controlled factors
- `max_experiments`
- bootstrap count/seed
- implementation/runtime provenance digest
- 新規context-bound Studyは `controlled_study_plan_v3` を使い、`StudyResearchContext` をStudy digestへbindする。final-eligibleな場合はpreregistered `final_evaluation_start` / `final_evaluation_stop_exclusive` も持ち、final startはdevelopment Datasetに含まれる全timestampより厳密に後で、かつ申告済みconsumed-evidence scopeはすべてfinal start以前に終了していなければならない。replay未使用でもDataset内または既知evidenceとして消費済みの期間をunusedとして再分類しない。

`controlled_study_plan_v1` / `controlled_study_plan_v2` はhistorical Studyのread/inspection互換として維持し、後から `research_context` を追加して新しい意味へ再分類しない。bootstrap v1/v2からはv1 Plan、historical bootstrap v3からはv2 Plan、新規bootstrap v4からはcontext-bound v3 Planを作る。v3 Planは直接のdevelopment-only Studyではfinal windowなしでもよいが、bootstrap v4はfinal-eligible contractとしてfinal windowを必須にする。

`controlled_study_plan_v4` はdevelopment-onlyのversioned protocolを明示する。現行の `ppo_holding_duration_v1` は、H=0のObservation-v3 PPO baseline、5個の事前登録seed、`PPO_MINIMUM_HOLD`だけのcontrolled factor、最大実験数4、および完全一致するrisk config（max gross 0.5、max absolute weight 0.1、turnover capなし、drawdown deleveraging 10%、stop 20%、その他は既定値）を必須とする。v4はfinal-evaluation windowと `StudyResearchContext` を持たず、既存のfinal authorization contractには参加しない。`controlled_study_plan_v5` は同じprotocol ruleを保ちつつ両方のfinal-window timestampと `StudyResearchContext` を必須化する。v5はfinal startがdevelopment Datasetと申告済みconsumed-evidence scopeの両方より後であることを要求し、frozen WINNER後のone-shot authorizationで参照できる。

新しい `ppo_shared_cash_holding_duration_v2` は `controlled_study_plan_v6` と `canonical_m2_bootstrap_config_v6` にのみbindする。5 seed・4 horizon・同じH=0 baseline / costs / capital / riskを維持するが、選定母集団を共通資金の全symbol口座へ変える。seedごとに、baselineとcandidateの両方がflat・未約定残なしで終端決済を完了し、各portfolioのrealized maximum drawdownが20%以下、candidateのpaired total-return差のseed中央値が正の場合だけeligibleとする。primary scoreはcombined portfolioのtotal returnをseed間で取った中央値で、同点は短い保有期間を選ぶ。独立per-symbol returnsの平均は選定に使わない。このprotocolの共有口座評価は、PPOがsingle-symbol episodeで学習される現行training contractをjoint-portfolio trainingへ変えるものではない。

Canonical bootstrapではDatasetの最終timestampが `data_stop_exclusive` と一致するため、v5 configは `final_evaluation_start > data_stop_exclusive` をsource取得前に検証する。bootstrap v1-v4 configの境界semanticsは変えない。

Study作成時にRun Coreの共通resolverでbaseline configを事前解決する。独自のfeature/symbol/timestamp resolverをexperiments層に作らない。

直接構築するStudy/Run/Freezeの不変rosterのうち、symbol/feature名・seed・allowed factor・decision/parent digestの共通tuple validator、およびRunのfeature/fit symbol index・PPO global feature rosterは組込みの `tuple` のみを受理する。長さ・真偽値・列挙を派生型のhookへ委ねず、要素を隠したrosterを固定済みの契約として受理しない。旧v1 Runでも空のglobal rosterは組込み空tupleに限定し、v2以降のglobal feature名の既存固定契約、正常な空roster、native整数indexの順序、既存JSON schemaと正常なpayload/digestは変更しない。これはcontainerの検証であり、あらゆる要素型の真正性や経済実行認可の証明ではない。

共通の非空text・SHA-256 digest validatorも組込みの `str` のみを受理し、派生型の真偽値・比較・hash hookを実行する前に拒否する。既存の非空条件・lowercase SHA-256形式・正当なJSON payload/digestは維持する。 Run v1/v2の暗黙のsequential training layoutにも比較前のnative文字列検査を適用し、全Run schemaのlayout、およびStudyのfinal window時刻文字列で派生型のhookを実行しない。正常なlayoutの省略・明示fieldとcanonical ns timestampの既存形式は維持する。これは直接構築/in-memory入力の局所契約であり、全artifact readerや外部sourceの真正性を保証しない。

直接構築するExperimentDecisionのdecided_at、ExperimentFailureのrecorded_at、StudyFreezeのfrozen_atは組込みのtimezone-aware `datetime` に限定し、派生型や型偽装objectの日時変換・型hookを評価する前に拒否する。正当なUTC等価offsetのcanonical時刻とdigestは維持する。任意のcustom tzinfo実装の不変性までは保証しない。

Study lifecycleのin-memory codec readerも、JSON object境界で組込み `dict` と組込み文字列key、配列境界で組込み `list`、非空text境界で組込み `str` を要求する。StudyPlanのschema lookup、field roster比較、列挙、Enum変換、日時parseより先に該当型を検査し、analysis bindingの外側・内側schemaも組込み文字列であることを比較前に確認する。派生objectによるseed/判断/日時/schemaの置換を `ArtifactIntegrityError` として拒否し、正当なJSON・既存schema・canonical digestは維持する。さらにpersisted Comparisonのfactor_effectとanalysis bindingのanalysisは、canonical hash/owner変換より先に入れ子のJSON値を組込みdict/list/str/int/float/bool/nullに限定し、循環参照を拒否する。native共有subtreeは受理し、Comparisonの既存参照digest・文字列・数値診断と直接構築時のcanonical container変換契約を維持する。 非有限数値などcanonical変換・符号化時のValueErrorはComparison ownerでContractViolationError、persisted readerでArtifactIntegrityErrorとして元causeを保持して拒否する。analysis bindingのcanonical digest計算でもValueError（UnicodeEncodeErrorを含む）をArtifactIntegrityErrorに分類し、既存のrecursion・UTF-8固有診断を維持する。これは該当codec境界の局所契約であり、任意のin-memory object graphの資源上限、並行変更、外部sourceの真正性やfilesystemの原子性を保証しない。

Runの有限数値validatorおよび同じcodecの数値readerは組込みの `int` / `float` のみを受理し、派生型の数値変換hookを実行する前に拒否する。正常な整数・浮動小数点JSON、有限性、既存の閾値・範囲・canonical digestは維持する。外部callerは数値を明示的に組込み型へ正規化してから渡す。 整数専用readerは組込みの `int` のみを受理する。ネストした `PreTradeRiskConfig` は数値fieldの組込み整数・浮動小数点型を保持し、旧v5〜v7 Run payloadに記録された `1` と `1.0` のcanonical digestを読み戻し時に同一化しない。真偽値・派生数値型は数値fieldでは直接構築時とreaderの両方で拒否し、明示された `emergency_turnover_override` boolean fieldは組込みの `bool` のみを受理し、型偽装hookを呼ばない。

StudyPlanのbaseline_configとExperimentDefinitionのcandidate_configには正確な `ResolvedRunConfig` 型だけを受理する。派生型や `__class__` の型偽装をfield access・serializationより前に拒否し、検証済みfieldと保存payloadの乖離を防ぐ。正常な既存のRun schema、payload/digestは変更しない。Bootstrapのbaseline、execution_economics、research_contextおよびStudyのresearch_context、requested/resolved Runのpretrade_risk_configは、それぞれ宣言された正確なowner型（既存schemaで許容するnullは維持）をfield access・serializationより前に要求する。requested/resolved Runのterminal settlementとrequested Run parserのemergency overrideは組込みboolだけを受理する。Bootstrapのcanonical baseline projectionの再構成・照合は引き続き必須であり、正常なpayloadとdigestを変更しない。 Study / Experiment / Verification / Decision / FreezeのEnum fieldおよびStudy・bootstrapのallowed_factors rosterは宣言された正確なEnum型（rosterは組込みtuple）を受理し、型偽装や派生objectのhookを先に呼ばない。凍結されたfieldと保存payloadのidentityを一致させ、WINNERには選定証拠とstrategy、CONTROLLEDには非空の差分と違反なしを要求する既存条件を迂回させない。正当なEnum値・JSON schema・digestは維持する。

requested Runの数値・整数・文字列・名前rosterも派生型や型偽装hookを評価する前にnative型を検査する。名前rosterの正常な組込みtuple/list入力は従来どおりtupleへ正規化し、正常な数値の変換順とJSON/digestを維持する。これはrequested Runの該当fieldの契約であり、任意の外部Mapping実装や全Python objectの真正性を保証しない。

Historical v3 Studies remain immutable. Current Run Core creates `resolved_run_config_v7`, which retains v6 PPO Observation, global roster, training layout, minimum-hold, terminal settlement, optional pre-trade risk and supervised forecast horizon, and additionally binds `forecast_switch_cost` as explicit `null` or finite non-negative number. `null` preserves the previous forecast controller behavior; a numeric scalar opts Ridge / LightGBM into cost-aware intent selection. The first M2 global roster remains intentionally empty. Observation schema, terminal settlement, and risk config are Study-fixed. A duration Study uses the same age-aware v3 observation for its freshly trained H=0 baseline and every candidate. `PPO_MINIMUM_HOLD` alone may change `ppo_minimum_hold_bars`; `PPO_TRAINING_LAYOUT` alone may change the layout/rollout pair. New Run results use `lean_candidate_result_v10` for both per-symbol and optional shared-cash evaluation; it binds the positive-integer supervised horizon, explicit cost field, risk config, full evaluation-period coverage and training/replay suppression counts. Historical v8/v9 result schemas and v1-v6 resolved-run configurations retain their exact read/inspection field contracts: the new cost field cannot be retrofitted into older payloads.

The supervised forecast horizon defaults to 24 hours, accepts only positive integers whose exact duration fits signed `datetime64[ns]` (at most 2,562,047 hours), and is passed unchanged to both forecast fitters. Canonical Study creation and Experiment definition reject any other value before Dataset resolution or candidate fitting. The per-run capability does not add a `FORECAST_HORIZON` controlled factor or authorize a 24-hour versus longer-horizon Study; such a comparison still requires a separate preregistered design with common eligible feature anchors and label-maturity cutoffs.

historical `resolved_run_config_v1` / Study artifactはread/inspection互換のため維持するが、current v2 Runをv1 Studyへ継ぎ足すことは許さない。EvidenceSet生成は実行前のfixed-field照合でv1/v2混在をfail-closedにする。旧Studyを新Observationへ暗黙migrationせず、新しいObservation contractで研究を続ける場合は新Studyを作る。

## Study-owned EvidenceSet

Candidate CLI、Study作成・既存Studyの入力検証、EvidenceSet、Canonical M2 bootstrapのpublication/reload/inspectionは、同一loader passで得た検証済みartifact identityとDataset本体を対にして使用し、既存StudyではStudy pinへ照合する。bootstrapは各検証段階でこの対をStudy照合にも渡し、最後のwhole-root inspectionは改めて一つの対を検証する。各Candidate Runも、読み込んだ不変summary/returns/provenance自体から既存のsemantic artifact digestを計算し、その同じsnapshotの内容をseed不変性やconfig検証に使う。別のpath再読込から得たdigestを先の内容に結び付けない。既存schema・digestは不変であり、この境界はfilesystem全体の原子的snapshot、公開後の第三者書換え防止や外部真正性を証明するものではない。

Candidate Runの `summary.json` と `provenance.json` は実wire bytesの合計64 MiB（67,108,864 bytes）を上限とする。writerは両方のencode済みbytesの合計を公開先directory作成前に検査し、readerはsummaryに消費したbyte数を差し引いた残予算でprovenanceの初期statを検査してからbinary returnsを開く。3 fileとも `read_regular_file_snapshot` で初期size+1 byte以下のsnapshotを取得し、検査済みbytes自体からraw SHA-256/sizeを導出する。無制限の事前hash passで読込予算を確定しない。正常な保存形式・raw digest・semantic digestは変更しない。合計上限を超える既存Run metadataは拒否する（歴史的artifactの容量調査・変更は行わない）。binary returnsの初期size/展開後memory、JSON encode/decode heap、Study全体の累積byte上限・atomic snapshotは保証しない。 Candidate Runのmetadata decoderで再帰上限に達した場合はmalformed JSONの `ValueError` として拒否する。decode成功後のsummary/provenance freeze、provenanceのimplementation/runtime digest、loaded artifactのsemantic digest計算で再帰上限に達した場合も、対象境界を示す `ValueError` に分類して元の `RecursionError` をcauseに保持する。正常なidentity・schema・canonical bytesは不変。固定の最大JSON階層数、writer側の再帰エラー分類、任意のPython stack/heapに対するresource保証は導入しない。

Controlled Studyは外部で生成済みの好都合なRunを後付け登録しない。`execute_evidence_set` がStudy seedごとに1 Runを生成し、Run Coreのconfig resolution、execution、provenance、artifact publication/load/inspectionを通す。

EvidenceSet内で変えてよいのは `ppo_seed` だけである。EvidenceSetのsemantic configとそのdigestからは `ppo_seed` を除外し、seed policyはordered `ppo_seeds`として別にidentityへbindする。各Run artifactには実際の `ppo_seed` を保持する。Load・Study reconstructionは各Run artifactのpersisted candidate/evaluation fieldsからresolved configを再構成し、EvidenceSet semantic config、凍結した `StudyPlan` baseline、`ExperimentDefinition` candidateと照合する。Studyの各Runは `StudyPlan` のdataset ID、artifact schema、artifact digestにも一致しなければならない。Run schemaが古く実際のfieldを保持しない場合、そのfieldをmanifestから補完せず、検証可能なschema範囲だけで照合する。宣言されたRun schemaより新しいparameter、observation、replay fieldが残っている場合は、config projection前に拒否する。config identityはcanonical JSONで比較し、boolと整数の型差を保持する。この照合はpersisted parameter evidenceを凍結configへbindするものであり、artifactをself-consistentに全面書換えした場合の実行・学習真正性を証明しない。

EvidenceSetのpublicationとloadは、実際に読込んだRunのimplementation/runtime provenance digestを凍結StudyPlanに照合する。expected_planがあるloadではordered seed rosterとsymbol rosterも凍結値を正本とし、最初のRunの自己申告で代用しない。plan未指定でも全seedのimplementation/runtime digest一致を要求する。保存済みStudyの読込では当時の凍結digestに照合し、現在の実行環境で再計算したdigestへの暗黙migrationは行わない。この検査は外部真正性や自己整合した全Studyの全面改変を証明するものではない。

`controlled_evidence_set_v1` のmanifestと各run digest entryは既存writerのexact field rosterを要求し、fingerprintに束縛されない余分なfieldを拒否する。直接構築する `EvidenceSet` でもseed rosterとrun digest rosterはnative tuple、各run digest rowはnative整数seedと文字列digestの2要素tupleに限定する。bool・float等の整数との等価比較や可変listによる検証後のidentity変化を認めない。正当な既存manifestの空白・key順、schema・fingerprint・seed順序は変更しない。

Studyで維持するordered strategy rosterは `StudyPlan.STRATEGY_NAMES`、そのうちPPO seedを変えてもraw returnsが完全一致しなければならないrosterは `StudyPlan.PPO_SEED_INVARIANT_STRATEGY_NAMES` をsource contractの正本とする。現行契約では `ppo` だけがPPO seed依存を許される。rosterをarchitecture docs側で別途列挙・管理しない。

1 seedでも失敗した場合、complete EvidenceSetはpublishしない。EvidenceSetとanalysisはbundle staging内で完成させてから一度だけrenameするため、partial candidate/baselineを有効evidenceとして残さない。

## Controlled Experiment

`ExperimentDefinition` はcandidate実行前に存在し、sequenceを即時に消費する。sequenceは1始まりで連続し、`max_experiments`を越えない。

各Experimentは1つの `ControlledFactor` だけを宣言する。`define_experiment` と `run_experiment` はresolved semantic configを使い、no-opや宣言factor以外の変更を候補定義の公開・candidate実行より前に拒否するため、無効な設定で学習費用を使わず、budgetも消費しない。verificationは実行済みEvidenceSetを独立に再照合し、raw-return invariant driftや保存artifactの差分が見つかれば `INVALID` として記録する。`INVALID` evidenceはlineageに入らない。

現行factor:

- `FEATURE_SET`
- `RULE_SIGNAL`
- `RULE_THRESHOLDS`
- `FORECAST_THRESHOLDS`
- `FIT_SYMBOL_SCOPE`
- `PPO_TRAINING_BUDGET`
- `PPO_TRAINING_LAYOUT` (`ppo_training_layout`と`ppo_rollout_steps_per_env`の組)
- `PPO_MINIMUM_HOLD` (`ppo_minimum_hold_bars` only; Observation v3 remains Study-fixed)
- `GROSS_BUDGET`
- `FORECAST_SWITCH_COST` (`forecast_switch_cost`だけ。Ridge / LightGBMのみopt-in)

`FORECAST_SWITCH_COST`は経済実行の認可ではなくresult-blindな一因子契約である。新しいv7 Study内で`null`と事前固定の片道simple-return proxy（fee 5bp + spread 2bp = `0.0007`）を区別する。予測は同じ24h log-return label、model/feature/fit/thresholdは不変。単位を混同せず、actual filled weight `w`、target `a`、log forecast `f`に対し`U(a)=a*expm1(f)-c*abs(a-w)`の厳密な改善条件を`log1p`境界で判定する。等号で取引せず、ledger fee・hard risk・executionは変更しない。

- **G0**: 費用proxyが取引回数を抑制し得ても手数料後利益の改善は未検証。最安の反証は人工のentry/exit/reversal、等号、nonfinite、partial-fill/cached targetの境界テスト。単位・strict判定・旧互換性に反例があれば経済実行前に停止する。旧ridge-only #626の結果は単位訂正前の実装にのみ帰属し、新方式の利益証拠へ昇格しない。
- **G1**: `CandidateRunConfig → LeanCandidateConfig → Ridge/LightGBM adapter → CostAwareForecastIntentController`にのみcostを渡し、PPO・rules・controlsへは渡さない。v7 Run digest・v10 result・EvidenceSetのidentityは`null`と数値を区別する。
- **G2**: production helperと独立に単純収益のutility差を計算してlog-domainの厳密不等号と突き合わせる。無効なcost、旧schemaへのfield注入、宣言factor以外の設定差、PPO/cash/rules/controlsのraw-return driftを拒否する。source真正性、実spread、fill、統計優位性はこのoracleの対象外。G0-G2のresult-blind reviewと別のG4認可までdevelopment P&L、unused/final、liveは実行しない。

factorごとに影響しないstrategyのraw returnsを完全一致で検証する。dataset identity、symbol roster、Study seed policy、implementation/runtime provenance、Study-fixed fieldが変わってもINVALIDである。

`ppo_holding_duration_v1` はsequence 1〜4をそれぞれ72 / 168 / 336 / 504本の1時間barへ固定する。4件すべてのdefinitionを保存するまでcandidate実行を拒否し、freezeには4 armすべてのcomplete evidenceとdecisionを要求する。各armはPPOだけで評価し、H=0 baselineとcandidateの全seed-symbol accountが完了し、共通terminal settlement後に全口座がflatでactive order remainderがなく、全accountのrealized maximum drawdownが20%以下で、seedごとにsymbol平均したH=0比paired total-return差のseed中央値が正の場合だけeligibleにする。絶対returnが正であることはこのdevelopment screeningのeligibility条件に追加しない。eligible armのprimary scoreは、seedごとのequal-weight symbol mean total returnのseed中央値である。最高scoreを選び、完全同点は短い保有期間を選ぶ。eligible armがない場合だけ `NO_WINNER` を許す。StudyPlanの `research_question` にはこの全selection ruleを結果生成前に含める。これらの条件はdecisionとfreezeの両方で再検証し、保存artifactの直接改変もinspectionで拒否する。

`ppo_shared_cash_holding_duration_v2` は同じsequence / horizon rosterを使うが、`lean_candidate_result_v7` が保存・検証するcombined portfolio return seriesとshared-cash ledger identityを `controlled_evidence_comparison_v4` がseed単位に再集計する。v4 selectorは完全な5-seed roster、seedごとの同じreturn-period count、portfolioのterminal flat / no active remainder、return-seriesから再計算されたreturn / drawdown、cross-seed median / worst summariesを検査する。baselineまたはcandidateのどれか一つでもterminal settlementが不完全、どれかのrealized portfolio drawdownが20%を超過、またはpaired median excessが正でなければcandidateを拒否する。scoreはcombined candidate portfolio total returnのseed中央値。decision、freeze、inspectionは同じpure selectorを再実行し、v3 per-symbol schemaへのdowngradeも拒否する。 Candidate Run writerは既存のfloat数量・未約定・期間・termination条件で完了と判定する場合も、BookStateのexact数量がすべてゼロでなければpublishを拒否する。shared-cash ledgerのexact終端数量は全銘柄でcanonicalな `str(Fraction(0)) == "0"` を要求し、v7/v9/v10 readerも完了を宣言するartifactについてfloat変換によるゼロ判定を行わない。正当な既存writerのbytes/schema/digestと非完了判定は変更しない。per-symbol旧readerは保存されていないexact数量を復元・証明できない。

## Analysis semantics

既存のpaired-return / block-bootstrap / seed robustness primitiveを再利用する。 Circular moving-block bootstrapは短い/縮退sampleでも有限な一次元差分・整数のseed/countを先に検証し、観測平均・resample平均・区間・中心化平均のoverflowを拒否する。正当な旧sampleの乱数stream・統計式・縮退規則は変えない。長いmulti-row block（128行以上、block size > 1、index加算がnative intpで表現可能）では、従来と同じscalar RNG call順で開始indexを生成し、呼出内の一つのnative index scratch bufferにcircular offsetを展開する。全sampleを従来と同じ順でfloat64 gather/meanし、端数blockは従来どおり切り捨てる。短いsample・singleton blockは旧経路を維持する。別呼出へのcacheや全drawの巨大matrixを持たず、統計式・保存identityを変更しない。Seed robustnessはreturn kind・長さ・従来の年率period設定に加え、実経過時間を反映した有限な正のeffective annualizationをpaired比較の既存許容差で照合する。effective annualizationの照合は絶対許容差1e-12・相対許容差0とし、異なる年率時計を集約しない。elapsed_yearsの有無自体や各sampleの実timestamp一致を証明するものではない。

- deterministic strategyはseed複製を独立sampleとして数えない。
- PPOはStudyで登録した同一seedをbaseline/candidateでpaired比較する。
- seedごとの結果を保持し、複数seedから単一の架空p-valueを合成しない。
- PPOのcross-symbol candidate metricsは各symbol内でfrozen seedを先に集約する。total return / turnover / total costはseed中央値、maximum drawdownはseed内worstを使い、その後にsymbol間のdescriptive summaryを計算する。これによりseed数をsymbol weightへ変換しない。
- `controlled_evidence_comparison_v2`のcross-symbol summaryはdescriptiveで、symbolごとにseedを集約してからsymbol間summaryを作る。`ppo_holding_duration_v1`は`controlled_evidence_comparison_v3`のcross-seed / symbol-account summaryを使い、`ppo_shared_cash_holding_duration_v2`は`controlled_evidence_comparison_v4`のcombined shared-cash portfolio summaryを使う。v3はseed内symbol平均returnと全seed-symbol accountのworst drawdownを、v4は各seedの一つのportfolio return / drawdownを保持し、protocol別selectorがregistered rosterと集計式を再検査する。
- 一般Studyの新規factor-effect payloadは`controlled_evidence_comparison_v2`を使う。persisted `controlled_evidence_comparison_v1`はhistorical first-seed candidate-metric semanticsでread/inspection再計算し、immutable comparisonを暗黙migrationしない。duration protocolのinspectionはv3を要求し、v1/v2へのdowngradeを拒否する。
- symbolは同calendar shockを共有し得るため、cross-symbol significance claimを作らない。
- symbol別結果、正負count、median、worst/best、drawdown/cost/turnover等はdescriptive evidenceとして保持する。

保存済み `controlled_evidence_analysis_v1` は、内側のanalysis digest・外側のbinding digest・EvidenceSet fingerprintを検査しただけでは解析内容の真正性を証明しない。Study reconstructionは同じ読込済みRun snapshotと凍結Planの `n_bootstrap` / `bootstrap_seed` から既存の `analyze_evidence_set` を再実行し、baselineと全candidateの解析内容全体をcanonical JSONで照合する。欠落・余分なfield、seed/symbol roster、型、統計値やbootstrap条件の差異は、両digestを再計算しても拒否する。比較・decision前のcandidateも対象とし、同じ再構築内で各evidence nodeを一度照合する。正当な既存v1のwriter、保存形式、fingerprint、統計式、乱数streamは変えず、artifactを上書きしない。再構築は派生統計の計算費用を伴い、当時と異なる数値runtimeのbit-level互換性、自己整合した全Studyの改変防止、経済評価の真正性を保証するものではない。

## State machine and lineage

Study mutationは`StudyStore.mutation_lock()`でprocess間serializeし、各mutation前にdisk artifactからstateを再構築する。別DBやin-memory pointerをstateの正本にしない。 read-only `inspect_study` は同じlock inodeの読取scopeをdisk graphの再構築全体にわたって保持する。POSIXでは既存lockをO_RDONLYで開き、協調的writerの排他lockが解放されるまで待って共有flockを取得する。別readerとの並行検査は許し、scope内のJSON読取は同じlockを再利用する。同一Storeで共有scopeからmutation lockへのupgradeと直接JSON公開は拒否する。Study graphのwriterはmutation lockを保持する必要があり、独立したwrite-once JSON公開primitiveは従来どおりlock fileを暗黙に作成しない。Windowsの既存排他byte-range lockは維持する。inspectionとmutationが別moduleでもstate authorityはfilesystemのままであり、非協調的なwriterに対する全graphの原子性を保証しない。

```text
create_study
  → run_baseline
  → define_experiment
  → run_experiment
  → verify_experiment
    ├─ INVALID: terminal / budgeted / lineage不変
    └─ CONTROLLED
         → compare_experiment
         → decide_experiment
           ├─ ACCEPT_CANDIDATE: candidate EvidenceSetをlineageへ追加
           ├─ KEEP_BASELINE: lineage不変
           └─ INCONCLUSIVE: lineage不変
```

candidate EvidenceSet完成前の実行失敗は `record_experiment_failure` で `FAILED` terminalとして記録できる。FAILEDはbudgetを消費し、lineageへ入らず、complete candidateを後からFAILEDへ書き換えることはできない。

後続Experimentのbaselineは初期baselineまたは過去の`ACCEPT_CANDIDATE`で到達可能なEvidenceSetだけである。KEEP/INCONCLUSIVE/INVALID/FAILED candidateを復活させない。

Experiment definition・verification・decision・failure・Study freezeの`schema_version`は、それぞれ実装済みのv1のみを構築・読込時に受理する。未知のversionを同一field集合や自己整合digestだけでv1として解釈しない。既存v1のfield・canonical bytes・digestは変更しない。 これら5種類のcodecはschema文字列の真偽値評価・比較・変換より前にネイティブ`str`型を検証する。 `ControlledVerification`の4つの参照digestはネイティブ`str`の小文字SHA-256のみを受理し、比較・ハッシュ動作を上書きできる派生型を保持しない。 `changed_paths`はネイティブ文字列のtupleを要素とするネイティブtuple、`violations`はネイティブ文字列のtupleとして、集合化・比較より前に検証する。

## Freeze

`freeze_study` は全Experimentがterminalである場合だけ一度だけ`freeze.json`をpublishする。

- `NO_WINNER`: selected evidence/strategyを持たない。
- `WINNER`: 過去の`ACCEPT_CANDIDATE`でlineageへ入ったEvidenceSetと、5 candidate strategyの1つだけを選べる。controlsはwinnerにできない。 `selected_strategy`は候補名と一致するネイティブ`str`に限定し、比較動作を上書きする派生型を公開前に拒否する。

freeze artifactはStudy digestと全decision digestをbindする。再構築時にもdecision lineage、terminal状態、WINNERのaccepted lineageを再検証する。freeze後はbaseline/definition/run/verification/comparison/decision/failure/freezeを含む全mutationを`StudyFrozenError`で拒否する。

## Artifact layout

```text
<study>/
  plan.json
  baseline/
    evidence/
      manifest.json
      runs/seed-*/{summary.json,returns.npz,provenance.json}
    analysis.json
  experiments/
    0001/
      definition.json
      candidate/        # complete EvidenceSetがある場合
      verification.json # candidate完成後
      comparison.json   # CONTROLLEDのみ
      decision.json     # comparison後
      failure.json      # candidate完成前FAILEDの場合
  freeze.json            # terminal Studyのみ
```

`.mutation.lock` は同期primitiveでありresearch evidenceではない。canonical evidenceはappend-onlyで既存targetを上書きしない。

Study JSONのappend-only公開は同じtarget名を上書きしない。POSIX LinuxでのステージングJSON公開は、`fsync`済みで開いたままのregular-file descriptorを`/proc/self/fd/N`から`linkat(AT_SYMLINK_FOLLOW)`でhard-linkし、source basenameだけを別ファイルに替えてもその偽bytesを正式公開しない。公開失敗・成功後cleanupでは、作成済みの`(st_dev, st_ino)`と一致する通常ファイルだけを削除対象にし、未作成・置換されたstage名は残す。公開後のcleanup失敗は`PublishedArtifactCleanupError`として非再試行を明示する。**これはstage名の確認直後に非協調的writerが差し替える`unlink`競合、親directoryの同時差替えやopen済みinodeそのものの改変までを原子的に防ぐ保証ではない。** Linux以外のhard-link fallbackはsource inodeの差替え耐性を主張しない。強い攻撃者モデルの制約と#1131で確認した隔離境界は後述する。

## Failure / tamper contract

`StudyStore`のrootと公開先のpathは、生の`..`成分を含む入力を正規化やdirectory作成より**前に**拒否する。特に`symlink/../safe`を単純に`abspath`へ変換すると、実際のfilesystemが解決するinodeと異なるdirectoryへlockやevidenceを書いてしまうため、root初期化・状態更新・公開の各境界でfail closedにする。

loader/inspectionはsymlink、path traversal、malformed JSON、digest mismatch、Run artifact tamper、analysis mismatch、seed roster mismatch、context/provenance drift、stale reference、non-contiguous sequence、illegal terminal transitionをfail-closedに扱う。

協調するprocessが同じStudy mutation lock inodeを取得する場合、lock取得後に必ずdisk stateを再構築するため、freezeと新Experiment定義が同時に来ても、どちらか一方だけが先行状態へcommitできる。

POSIXで`O_NOFOLLOW`/`O_DIRECTORY`とdirectory-descriptor相対のopenが利用可能なら、`.mutation.lock`取得時はStudy rootまでのancestorをsymlinkを辿らずdescriptorで開き、lock fileも`O_NOFOLLOW | O_CREAT | O_APPEND | O_RDWR`で開いて`fstat`のregular-file確認後に既存のprocess lockを取得する。Studyの公開時もtarget parent/rootを記述子に固定し、非置換のfile link/dir renameに使う。公開先の中間親directoryも、POSIXではStudy-rootから開いたdescriptorを基点に`mkdir(dir_fd=...)`して各子を`O_NOFOLLOW`で開き、作成後に実体とpath identityを照合する。parentの検査後にrootや中間parentをsymlinkへ差し替えられても、外部directoryへ新規`mkdir`しない。directory builderのstagingは、swap可能な`self.root`の文字列pathではなく、open済みのStudy-root descriptorから得た`/proc/self/fd/N`（または`/dev/fd/N`）を基点とする。これらkernel-heldなprocess-fd prefixは、同一スレッドで進行中のStudy公開処理が一時登録したdirectory descriptorの番号・device・inodeが開いた実体と一致する場合にだけ`dup`する。任意の呼出し側が指定した未登録`/proc/self/fd/N`や`/dev/fd/N`は拒否し、その子孫は従来通り`O_NOFOLLOW`で辿る。公開処理終了時には登録を解除する。正当な入れ子StudyStoreのlockとverified readerも同じ記述子基点を認識する。staging leaf自身もbuilder呼出前にno-followで開いたdirectory descriptorへ固定し、builderには登録済みのleaf process-fd pathを渡す。leaf名のsymlink差替えでbuilder書込先が外部へ転送されることは、保持したleaf directory descriptorによって防止し、builder終了時のinode再照合までに検出した差替えは拒否する。ただし照合後から`renameat2(RENAME_NOREPLACE)`までの間に別の通常directoryへ差し替えられると、検証済みinodeではなくその別directoryが一時的に公開され得る。現行実装はrename後に公開先のinodeを保持したstaging descriptorと照合し、不一致なら公開先を別の拒否名へ非置換renameして内容を保存し、integrity errorとする。復旧rename自体が失敗した場合は公開先が不正な状態にある可能性を`PublishedArtifactCleanupError`として報告し、retryを許可しない。失敗時のstaging cleanupは元のdescriptorを照合し、そのdescriptor相対で子を削除するため、差し替えられたstaging名のディレクトリを再帰削除しない。**しかし公開から事後照合・退避までの短い間に非協調的readerが不正な内容を観測する可能性は残る。** この競合は#1131の使い捨て負例で再現された。source単独で完全なatomic publicationを主張しない。強い公開境界の成立には最終公開のsource inodeを原子的に束縛するか、非協調的writerがsource名を書き換えられないと検証された境界が必要で、事後照合・rollbackだけでは代替できない。root名を同時に差し替えられてもbuilderの書込先が別のディレクトリへ転送されず、変更後のpath identityは公開前・公開後に検査する。事前のpath check直後にleaf/rootがsymlinkへ差し替わっても、外部fileへlockを誤って向けずfail-closedにする。portable fallbackは静的なsymlink/junction/nonregular-fileを拒否するが、同時差し替えのatomic防御は保証しない。いずれの場合も、悪意ある通常file inodeのunlink/recreate、open済みinodeへの書込み、非協調的なwriterによる複数lock inode生成を完全には防げず、敵対的filesystem全体にわたるserialization証明ではない。

`StudyStore.publish_directory_once`はbuilderから公開後のinode検証と必要な退避まで同一Studyのmutation lockを保持し、`StudyStore.read_json`はPOSIXで非blockingなshared lockを取得できなければ拒否する。同じStoreからの再入時も、未commitの公開先以下にあるJSONは拒否する。別Store・別processによる公式readerの競合を含む合成回帰で、公開完了前の読取を拒否できる範囲を固定する。ただし`Path.open`等の非協調的な直接read、lock inodeの外部差替えや既公開bytesの改変までの保護ではない。前段の#1131の制約は残り、完全なfilesystem-level atomic publicationを宣言しない。

POSIXのdirectory公開前後のdescriptor inventoryは、各regular fileについてopen直後のsizeを読込予算とし、非buffered I/Oで最大size+1 byteまでを読み取る。途中のEOF・予算超過はintegrity errorとし、期待sizeと一致したbyte列のみをhashする。公開前に検出した異常はrenameに進まず、公開後の異常は既存の退避・非再試行規則に従う。これは読取中の増大を制限する契約で、初期sizeの絶対上限や全inventoryの累積byte上限ではない。

**明示的な同期付きdirectory公開（#1134）**: `StudyStore.publish_directory_once(..., sync_before_return=True)` はLinux・絶対Study rootの直下への公開に限定する。既定値Falseの旧経路は変更しない。呼出側は事前に安定した永続化済みrootとancestor chainを確立し、filesystemとstorageがfsyncを正しく実装する環境を選ぶ。既存のno-follow descriptor inventoryでregular fileをhashした同一FDをfsyncし、子directoryからstaging rootへの順でdirectoryをfsyncする。非置換renameと既存のinode/content再照合が成功した後、同じmutation lock内で保持済みStudy rootのcapabilityからreadable FDを得てfsyncし、root/parent identityを再照合してから返す。rename前のfsync失敗はoperational OSErrorとして拒否し、final nameを公開しない。rename後のroot sync失敗は`PublishedArtifactCleanupError`とし、公開済みbytesを削除・上書きせず、現物の調査なしに再試行しない。旧root作成処理のancestor永続化、非協調的writer、実電源断時のdevice/cache/filesystem保証や異なるOSへの対応を意味しない。process crashの観測も電源断の証明ではない。
**M2 Study JSON readの非協調的path/内容差替え拒否（#1131、software-only）**: `StudyStore.read_json`は既存のpublication shared lock／no-follow file openに加え、JSONをparseする前にtargetの検査時inode・size・mtime/ctimeと、実際にopenしたFD及びread後のFD／表示pathを照合し、別の正規file inodeへのrename、読取中のin-place変更、あるいはread後のleaf unlinkを拒否する。拒否時は`ArtifactIntegrityError`を保ち、旧Studyのserialized bytes・research decision・publication APIは変更しない。この照合は非協調的writerがすべての時点でpathnameを変更できないこと、同一inodeのABA、全Study JSONの累積byte制限やStudyのatomic publication保証を意味しない。

POSIXのcommit済みStudy readerは既存の `.mutation.lock` を読取専用descriptorで開き、単独JSON読取では非blockingの共有flockを取得する。`inspect_study` は同じinodeのblocking共有flockを再構築全体にわたって保持する。公開writerは従来どおり排他lockを取得する。lock未作成の旧writable rootでは既存のlock作成経路を維持し、既存lockのpermission/type errorからwrite openへfallbackしない。読取専用rootではtrusted writerがlockを事前作成する必要があり、未作成なら読み込みもfail closedとする。Windowsのlocking契約は変更しない。

強い非協調的writerへの対策は、専用のtrusted publisher UIDとworker UIDをOSで分離し、Study root・staging/target parent・ancestorの名前制御およびlockと公開物へのwrite権限をpublisherだけに与える運用が必要である。workerへの任意のbuilder実行権限やpublisher credentialの共有を許さない。実行identity・ACL・mount namespace/capability等は実際の配備で別途確立・検証する。0700やrootless containerだけでhost上の同一UIDを防げると扱わない。共有lockによるreaderのcommit検証は維持するが、非協調的直接readerの一時可視性、lockを用いたDoS、全graphの原子性、電源断耐性、実配備の権限分離をこのsource変更で保証しない。

**#1131の実機受入（2026-12-04、software-only）**: 管理者が[専用OS主体・保護runtimeの手順](../../deploy/m2-publication/README.md)を実行し、実UIDのStudyStore公開・障害復旧probeと、#1793の統合済み固定合成Full Study launcherを同じ保護環境で受入検証した。[最終証拠](https://github.com/shuntatsu/trade_rl/issues/1131#issuecomment-7407085694)と[完了済み監査](https://github.com/shuntatsu/trade_rl/issues/1131)の範囲は、trusted single publisherと別UIDのread-only worker、管理者固定のcode/runtime/input、実際の書込拒否と厳格な再読取に限定する。同一権限の非協調的writerへの完全耐性、別環境や本番serviceの配備証明、物理耐久性、実data研究・unused/final/liveの認可は含まない。実配備ごとの境界検証は引き続き必須。


ステージングdirectory作成の`mkdir`は作成inodeを開いたFDとして返さないため、作成直後にstage leafが別directoryへ差し替えられる余地もある。POSIXではbuilderを呼ぶ前に固定したFDからstage contentsを列挙し、**事前に一つでもentryが存在すれば拒否**して、未確認の代替directoryにあるentryをcleanupしない。これはforeign pre-populated stageを正式公開する既知の#1131反例への必要条件であり、**空の代替stageの差替えや確認後の追記まで防ぐ完全な作成inodeの証明ではない**。この制約は非協調的な同一権限writerを許す構成に残る。実機受入はそのようなwriterを許さない検証済みOS境界に限定し、同一権限writerに対するsource単独の解決を意味しない。

POSIXのdirectory公開では、builder終了時に保持中staging FDから正規file/子directoryの一覧とfile SHA-256を取り、rename後かつmutation lock解除前に同じFDから再検査する。予期しないfile追加・内容差替え・非通常file・不安定な読み込み・外部から書換可能な共有hardlinkはintegrity failureとし、公開先をrejected名へ退避する。共有hardlinkはbuilder完了時点でも拒否し、外部aliasによる公開後の変更を狭く抑止する。これは従来見逃していたbuilder終了後からrename直後までの**特定の混入**を検出する補強であり、追加のフルtree読込負荷を持つ。入力個数とnestingを制限して異常なstageの無制限走査を避ける。**rename後の検査完了前の非協調的直接readerと、ロック解除後に同一UIDで書き換えられるfilesystemの完全性までは保証しない。** 最終source inodeのatomic束縛または検証済み隔離の必要性、研究実行・final/liveの不認可は変わらない。

`research-assurance.md` のRESEARCH-001が定めるTier Dでは、入力Datasetとscopeの全体が既に消費済みとprovenanceで確認できるとき、同じ科学的parametersを保ったdeterministic reconstruction/evaluationとtechnical retriesを許す。各attemptはDataset manifest / `arrays.npz` SHA-256、scope、exact code HEAD、run recipe/parametersをbindし、成功outputにはfinal output SHA-256を加える。失敗attemptはparameters・error・logsをappend-onlyで残す。harness errorはdataを永久retireしないが、既存のscientific `FAILED` / `INVALID`、採用基準、candidate結果を消去・置換・post hoc変更する理由にもならない。

unused/final/sealed、mixed、または消費済みを立証できない入力はTier Uとして、既存のstrict authorization・candidate freeze・one-shot・consumed-ledger controlsに従う。technical retryはsealed dataをunsealせず、Tier UをTier Dへ自動変更しない。

## What this does not prove

このworkflowがGreenでも、strategyのprofitability、実データ上のwinner、unused-futureでの再現性、production/live routingの安全性は証明されない。Canonical M2 bootstrap toolingの実装完了も同様に研究結果ではない。Canonical M2 Study lineの次の研究作業は、canonical real development bootstrapを実際に作成し、そのStudyでbaselineとControlled Experimentを実行して、`WINNER`または`NO_WINNER`へfreezeすることである。
