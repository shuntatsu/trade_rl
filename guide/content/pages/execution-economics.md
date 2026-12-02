## このページで答える問い

fee、spread、participation、borrowなどの実行条件をどこで決め、どこでP&Lへ反映し、二重課金をどう防ぐのか。

## 会計の正本は一つ

```text
ExecutionEconomicsProfile
          ↓
MarketDatasetの実行条件fields
          ↓
PreTradeRiskで実行可能なtargetへ制約
          ↓
MarketExecutor + BookState
          ↓
fill / fee / spread / funding / borrow / return
          ↓
Run diagnostics / raw evidence
```

Canonical M2では、Datasetへ解決済みの実行条件を持たせ、実行時の追加overlayはゼロに固定します。

## Datasetが実行条件を所有する

構築時の`ExecutionEconomicsProfile`でfee、spread、participation上限、borrow等の研究仮定を解決し、Dataset fieldsとcontent identityへ固定します。

その後の候補strategyは同じDataset economicsを使います。

## zero overlayが意味すること

実行時overlayがzeroでも、取引コストがzeroという意味ではありません。

```text
Dataset fee/spread/...  = 有効
追加runtime overlay      = 0
```

Dataset側で既に持っているコストをruntime側でももう一度控除しないための契約です。

## MarketExecutorがfillと会計を処理する

共通executorは少なくとも次を区別・記録します。

- order submissionとrealized fill
- fee
- spread / slippageとしてモデル化された実行条件
- participation / liquidity capacity
- funding
- borrow
- mark-to-market
- margin / liquidation状態
- `BookState`更新

partial fillなら、要求数量ではなくrealized fill quantityだけをpositionへ反映します。

Risk側でも、有限な入力ウェイトの差がオーバーフローして無限大のturnover・投影距離となる場合は拒否します。直接作られたrisk resultも、有限非負のturnover・投影距離と0〜1のrisk scaleが必要です。緊急フラット化マスクは真偽値配列に限定し、数値の暗黙変換で注文を平坦化しません。 目標ウェイト・現在ウェイト・リスク結果・緊急および縮小専用マスクと注文への目標入力も、会計と同じ欠損検査を通します。欠損の保持元や入れ子も確認し、ストライドビューなど所有元をnativeの参照だけでは検証できない配列も拒否します。型検証が必要なbool・数値ベクトルではobject配列を通常のdtypeへ昇格させません。同様に、上場廃止・非アクティブ銘柄の精算maskも一次元のbool配列に限り、整数・NaN・文字列・欠損フラグ付きのmasked arrayなどを暗黙に清算対象と見なさず、口座を更新する前に拒否します。口座数量・評価価格・契約倍率・清算価格・回復率などの数値配列も、欠損フラグ付きのmasked arrayから見えない値だけを取り出して処理しないよう拒否します。リスト・タプル・`deque`・`UserList`や、ABCに未登録の`__len__`／`__getitem__`型コンテナの内側に隠したmasked arrayも検出します。検査した添字値を一度だけsnapshotへ保存し、元コンテナをNumPy変換で二度読みしません。動的な入れ子コンテナのID再利用や循環参照もfail-closedで扱います。独自の`__array__`・`__array_interface__`・`__array_struct__`変換器は欠損情報が保持される保証がないため、属性取得が失敗する場合も含めて拒否し、通常の数値ndarray・リスト・`deque`・`UserList`・安定した添字型数値コンテナは従来どおり受理します。独自の`__float__`・`__index__`による未検査の変換も拒否し、通常のnative数値・Decimal・Fraction・NumPy scalarは従来どおり扱います。ndarrayの派生型でも実際のdtypeと要素を検査し、元の欠損参照を呼出し前に失った場合は復元できません。正しい数値配列は従来どおり処理し、不正な入力で口座を部分更新しません。

注文を処理する前に、対象銘柄と注文・約定時刻の整数indexを検証します。比較を上書きできる整数派生型や真偽値は受付けず、意思決定時点より後の注文提出・active注文状態・明示的な取消遷移の状態を持ち込めません。既知の注文の将来のeligible時刻は保持でき、約定はeligible以降・有効期限以内だけ認めます。これは現在の注文処理境界の検証であり、過去の全注文の真正性や実市場での約定保証ではありません。

Stateful注文処理が途中で失敗しても、入力口座・注文帳簿とその試行で進んだ確率的スリッページ乱数状態を保存せず、同じ入力から再実行できます。これは一回の実行呼び出しでの再試行条件であり、外部通知の取り消しや、並行して同じexecutorを共有した場合の完全なtransactionを意味しません。
さらに、約定時に本来かかる非ゼロの手数料やスリッページが、浮動小数点の限界で0へ潰れる場合は、無償約定と見せかけず帳簿更新前に拒否します。取引そのものがない場合や明示的なゼロ費用は従来どおり認め、floatで表現可能な微小費用も保持します。流動性capacityが非常に大きく、非ゼロの実約定でもparticipation比がfloat0へ潰れる場合は、legacyとstatefulの両方で、実際に非ゼロimpact率を課す設定なら無償約定にせず拒否します。真のゼロimpact設定や正の極小participationは許可します。ランダムなスリッページの乱数列を変えず、極小の中間値が0に潰れてもtail倍率を掛けた費用が表現可能なら回収します。板情報を使うpaper約定でも、非ゼロ数量と価格・契約倍率からの約定金額そのものが0へ潰れた場合は、手数料率によらず帳簿更新前に拒否します。これらはsource-levelの費用計算契約であり、実際の取引所で得られる利益を保証するものではありません。
`BookState`の保有価値とfunding前の評価は、NumPyがunderflow例外を要求していても、float64で表現できる極小の非ゼロ金額を維持します。非ゼロ保有がfloat0に潰れる場合、あるいは公開mutableな口座状態が非有限評価へ変化した場合は、帳簿を正しく見せかけずfail closedにします。生成時にfloat64へ正規化した口座配列を後からfloat32や整数配列へ直接置換した場合も、非意図的な精度変更・整数オーバーフローを防ぐため拒否します。処理バーのmark配列が不正な場合は、配当・利息・borrowを変更する前に拒否します。funding累積値はBookStateへのmark-to-market反映が成功した後だけ加算し、失敗した支払を実現fundingに見せかけません。バー終了時に配当・現金利息・borrow・funding・帳簿と証拠を更新する処理は、途中で失敗した場合に当該終了処理の変更を残さず、成功した場合だけ反映します。実行前の注文処理・fill・begin_bar段階までを一括で巻き戻す保証ではありません。契約倍率を後からNoneへ直接置換した場合も明示的なValueErrorで拒否します。
分割時も表現可能な正の極小マーク価格を保持し、0や非有限になる価格、および非ゼロの正確な数量が表示用floatの0に潰れる分割は数量を反映する前に拒否します。検証済みの新しい価格配列に置き換えるため、読み取り専用の旧配列や他の帳簿項目との共有メモリによる部分更新を防ぎます。 約定で変更される正確な残量が非ゼロなのに表示上の保有量が0になる場合も、現金・保有量・費用・約定回数の更新前に拒否します。真の残量0、表示可能な端数、および復元済みで今回の約定が変更しない既存の端数は保持します。

正の有限資産額でも、保有額・現金・marginを資産額で割った比率やgross／netの集計が無限大・NaNになる場合は、有効な口座診断値として返しません。netの通常集計がオーバーフローした場合だけ、すでに表現された各比率の正確な和で有限の相殺結果を回収します。通常の計算・丸めや非正資産時の既存診断値は維持し、口座は変更しません。
執行費用による資産枯渇は、正の実費用が執行直前の評価資産額以上の場合に限ります。固定額の誤差幅でゼロ費用や正の残存資産を誤って枯渇扱いしません。

`BookState.set_margin`では、公開後に変更されたcashや保有額が不正になっていないかを、margin利用額や清算判定の状態を書き換える前に確認します。明示的なmaintenance要件があってもこの確認を省かず、失敗した更新でmargin状態だけを先に変えることはありません。
また、流動性上限で切り詰めた非ゼロ数量について約定金額が浮動小数点の限界でゼロになる場合は、約定扱いにせず理由付きのno-fillとして返します。容量や保有数量を消費しません。表現可能な微小金額を一律に禁止するものではありません。

残数量が一致しても、注文種別・time-in-force（IOC/DAY/GTC）・明示有効期限・実行ポリシー等が変わった場合は古い未約定注文をcancel-and-replaceします。条件が同じ場合は既存注文のeligible時刻を維持し、毎回latencyをリセットしません。

明示的な `margin_mode="cross_strict"` は、初期・維持証拠金を一つの計算責務で評価し、実約定価格と手数料まで反映した帳簿commit前に新規・増加・反転の証拠金不足を拒否します。実約定がなければ費用も容量も消費しません。従来の1倍制限・policy identityは維持します。現段階のsigned-notional口座は先物ウォレット・信用負債の実会計や取引所の予約・清算仕様を証明しません。

明示的な固定 `margin_schedule` は、銘柄・売買方向ごとの段階証拠金を同じ計算正本に接続します。帯域ごとの限界料率を合計し、規則のDataset・単一通貨・時点・有効期間・source digestを固定します。欠落・未来時点・不整合は拒否します。取引所の動的な証拠金、部分清算、清算手数料、複数通貨担保はまだ別契約です。

未約定のクローズ注文を、約定済みの保有減少として新規注文のレバレッジ審査に使いません。既にgross leverage上限以内の場合も同じです。クローズが実際には約定しないときに、後続の買い注文だけが上限を超えて約定することを防ぐ保守的な契約です。このため、同じバー内で両方が約定できた可能性のある乗換えも、先行クローズの未約定中は見送ることがあります。

注文の消化率と実売買金額も分けます。`fill_ratio` と `unfilled_turnover` はsubmission時のreference priceで要求量と約定量を同じ基準へ揃え、価格変動だけで「全量約定」に見えないようにします。一方、`filled_turnover` はactual fill priceで実際に売買したnotionalを使います。 ごく小さくても0ではない注文は「注文なし」とは扱わず、未約定なら`fill_ratio=0`、約定した分だけ実際の消化率へ反映します。
注文基準価格で計算する要求金額や約定分金額そのものがfloatで表現できない場合は、0として証拠へ残さずfail closedにします。約定分については台帳へfillを書き込む前に検査します。

目標比率を数量へ換算するときは、口座残高と比率を評価したマーク価格を使います。取引価格との差だけで保有継続中に買い増しや売却を起こしません。指値・逆指値と注文の基準価格には、引き続き取引価格を使います。

非ゼロの目標比率を数量へ換算するとき、目標金額・1単位notional・数量・その数量を同じマーク価格で再評価した金額のいずれかがfloat境界で0や非有限値になる場合は、注文を黙って0数量へ変換せず失敗として扱います。真のzero targetだけは、価格とcontract multiplierの積が極端であっても0数量として扱います。この規則は初期帳簿、stateful reconciliation、single-symbol replay、directional PPOで共通です。

注文受付では、対象外の銘柄も含め、口座の全契約倍率が存在し、有限かつ正であることを先に検証します。不正な倍率による負の約定金額や受付を防ぎ、表現可能な正の極小倍率は維持します。明示的な注文でも、数量が非ゼロなのに注文審査で使う価格と倍率を掛けた金額が計算精度の限界でゼロになった場合は、約定時の例外に任せず受付時点で理由付きで拒否します。正の微小金額まで一律に拒否するものではなく、実約定価格に基づく台帳検証も残します。
受付時に使う仮想口座についても、保有量と金額の整合性を確認します。注文による予定数量・現金を計算した後、検査に通った場合だけ予約状態を更新するため、表現不能な金額で保有量だけが予約されることを防ぎます。
openでまだmarketableでない売りLIMITでは、最小発注額はlimit価格で判定する一方、未約定注文のリスク予約は処理barのopen価格で評価します。limit価格なら元本が正でもopen価格で予約後の保有価値がfloat0へ潰れる場合は、eligibleにせず理由付きで拒否します。表現可能な正の微小額は有効です。
目標比率から注文を作るreconciliationでも、既存保有を注文基準価格で再評価した金額が0や非有限へ潰れる場合はfail closedにします。一方、float64で表現できる正の極小金額は有効な保有として扱います。

まだ保有数量がない口座のエントリーでは、現在バーの市場データから評価価格を取得します。初期価格を省略して口座を作った場合も、仮の価格1で注文数量を求めません。入力の口座状態は変更せずに処理します。

LIMITのcost分類も注文名だけでは決めません。そのbarで初めてeligibleになったLIMITがprocessing openですでにmarketableなら、そのfillはliquidity-takingとしてtaker feeとfull spreadを使います。openではmarketableでなくbar内touchまでrestしたLIMITはmaker扱いです。また、前バーから残っていたLIMITは次バーopenでcrossしても既にrestingしていた注文なのでmaker扱いを維持します。この区別はfee/spreadの分類だけで、fill価格・fill数量・capacityを変更しません。

funding・borrow・配当・現金利息の計算では、非ゼロの寄与が浮動小数点の限界で0や非有限に潰れた場合、その支払をなかったことにせず口座更新前に拒否します。真のゼロ金利・ゼロ期間・ゼロ保有・ゼロ現金は引き続きゼロ効果として扱い、複数銘柄の正負寄与が正当に相殺する場合も合計0を許します。borrowのゼロ期間・ゼロ倍率は他の積を評価せず短絡し、strict NumPy設定でも既に表現可能な極小の保有価値と正当なcash flowを扱います。既存のfunding/carry計上時点や過去の研究証拠は変更しません。

区間収益は役割を分けます。`interval_net_return` は実際のfill・cost・funding・borrow・dividend・cash interestをすべて反映した最終equityの収益です。`interval_gross_return` は**同じ実約定経路**から明示cash flowを取り除いて価格損益を分離した診断値で、実際のfill priceを使います。OPENから期末までのasset returnへ事後position weightを掛ける近似や、costを0にして戦略を再実行した反実仮想ではありません。

現行の標準破産評価は`floor_zero`で、負債が出ても強制終了時の
book cashはゼロを下限とします。研究用の明示的opt-in
`insolvency_valuation="retain_debt"`では負債をraw bookへ保持し、
最初のeconomic terminationで以降の約定・carry・barを止めます。
この差は`insolvency_execution_policy_v2`と
`loss_metric_semantics=unbounded_simple_return_drawdown_v1`を含むexecution policy digestに
結び、旧bounded-metric prototypeやfloor-zeroと同じorder identityとして混ぜません。
retained-debt時は`interval_net_return`と`BookState.max_drawdown`もraw
equityに追随するため、simple returnは-100%未満、drawdownは100%超を保持できます。
一方、wealthが0以下では対数収益は数学的に定義できないため、
`interval_log_return`だけは従来の有限な下限診断値を維持します。負債損失の正本は
book cash/equity、unbounded simple return/drawdown、独立ledgerです。これは取引所の
清算再現、過去R3の実行証明やlive認可ではありません。

session calendarでclose-to-close間隔がnominal barより長い場合、closed-session gapのcash interest / borrowはnext-open fill前の保有・現金へ適用し、processing bar分だけをfill後の状態へ適用します。したがって、週末をまたいで新しく建てたpositionへ週末分のborrowを遡及させません。continuous cadenceでは従来どおり1 bar分をfill後の状態へ適用します。

発注単位の整数個数を正確に記録し、保有数量と注文残量の両方へ同じ約定を反映します。小数の表示値を繰り返し加減して、最後の1単位が決済できなくなることを防ぎます。現金は実際の約定数量から計算し、最小発注額に届かない本当の端数は保持します。

流動性の上限で部分約定になる場合も、注文数量と約定金額の上限に収まる最大の発注単位数を求めます。逆算時の小数誤差を理由に、有効な1単位を落としたり、上限を超えたりしません。

明示的な決済専用の成行注文は、約定時に残っている反対方向の保有数量までに制限します。他の注文が先に約定していても、決済注文が新しいポジションを作ることはありません。決済できなくなった注文残量は理由付きで失効し、費用は約定した数量だけにかかります。

従来のzero-target MARKET requestも内部では正確な保有数量を閉じるreduce-only注文として扱いますが、最小発注額や他の実行制約は免除しません。刻み幅なしで容量が足り、要求が射影された全保有量を覆う決済fillは実際の保有量を正確にゼロにします。刻み幅または容量で制限されたfillでは残量をそのまま保持し、端数を消去しません。

なお、古い呼び出し元のための `liquidate_at_close` は、現在のstateful注文処理とは別の互換APIです。強制成行清算では元のorder typeがLIMITでもtaker feeとfull spreadを使います。最小発注額に満たない注文や流動性不足で残量があれば、清算完了とは記録せず、消化率に未処理の保有量を含めます。刻み幅に乗らない元の保有量を、容量以上の約定に丸め込まないようにします。分割後の数量が内部で正確な端数を持つ場合も、未約定なら表示用floatに再量子化せずそのまま保持します。この保存規則は互換清算向けの明示的なopt-inであり、一般のabsolute target実行は従来どおりです。profile modeは従来どおりこの互換APIを拒否し、正規の経済評価・実運用に用いる契約へ昇格させません。

maintenance marginは各barのopen（約定前）、約定後の保有を足の不利な極値（ロングは安値、ショートは高値）で評価した時点、終値markと資金調達の後の3回確認します。複数銘柄を共有する口座では、すべての保有が同時にそれぞれの不利な極値にある組合せを最悪ケースとし、単独では割れなくても同時に割れれば清算します。割れた場合の強制清算価格は、寄り付きのgapなら始値、足の途中なら不利な極値、終値だけで割れた場合はmarkです。強制清算は無料ではなく、通常の約定と同じcostモデルでtaker fee・full spread・impactを課金し、`total_cost`と期間costに含めます（注文イベントやfill cash観測には含めません）。`floor_zero`では残る非負equity以上は課金せず、`retain_debt`では全額を債務に残します。研究resetに伴い互換modeはなく、short・レバレッジ口座の結果は保守側に変わります。非レバレッジ・ロングのみ・現金非負のspot口座は影響を受けません。

reduce-only rosterを省略したlegacy reconciliationでは、decision reference価格で見た実保有grossが`maximum_gross`を超えている場合に限り、同方向のより小さいMARKET targetもreduce-onlyになります。LIMIT/STOPと、空を含む明示rosterにはこの推定を適用しません。zero-targetのlegacy自動flatten契約も維持します。solventなprocessing-open bookがすでにgross leverage capを超えているpassでは、grossを下げる有効なMARKET reduce-only closeだけを受け入れます。このrecovery closeはexact inventoryをpass内で予約し、fill前のprojected exposureから差し引かないため、未約定closeが別のcloseや後続openingを認可しません。cap以下のpassは従来のpriority projectionとfill-time expiryの挙動を維持します。

取引所の保存済みルールと対象データを検証した専用設定を選ぶと、同じ方向の保有量を減らす注文を自動で決済専用にできます。この場合だけ取引所由来の最小発注額を免除し、別途設定した実行時の下限や、数量の上下限・刻み幅は守ります。新規建てと売買方向の反転は通常の最小発注額に従います。現在のルールを過去の相場へ適用することは研究上の仮定であり、利益の改善は別の比較で確認します。

明示したfill_cash_observerは、約定の正確な数量・実費用・BookStateの現金更新前後を、margin処理より前の別の観測レコードとして取得します。期間合計費用を事後配分せず、約定の順序を保ちます。拒否された注文にcash行は作りません。資金調達、配当、非注文清算などのcash変化はこの観測の範囲外であり、現金全経路の独立検証や実市場の真正性ではありません。省略時は旧注文イベントとledgerを変更しません。

## 商品別の明示イベント会計

`simulation/product_accounts/` の新しい口座APIでは、線形先物のwallet、実現・未実現損益、fundingを分離し、新規ショートの売却代金をwalletへ加えません。信用取引は資産別の残高・借入元本・未払利息を保持し、明示した借入・売買・利息計上・返済で更新します。先物注文の予約は銘柄・方向別の初期証拠金と残数量の費用を保持し、部分約定・取消・失効で消費分だけを解放します。未約定の決済を余力へ先取りしません。いずれも明示イベントと正確な有理数を使う不変状態で、digest付き復元が可能です。 先物専用口座でも固定の段階証拠金表と観測時刻を固定でき、同方向の追加注文は保有数量に続く証拠金帯で予約します。清算では、最大数量を決済すると費用で債務が残る場合でも、途中に維持証拠金を回復する数量があればその最小のlot数を選びます。

線形先物の明示清算イベントは、維持証拠金不足時に全未約定注文を取り消し、観測済みの価格と指定された約定可能数量・ロットを使って、維持要件を厳密に上回る最小縮小量を選びます。回復できなければ容量まで縮小し、残建玉・負債を保持します。通常費用と清算手数料は別記録し、同じwalletから一度だけ控除します。現在は均一維持率の商品別口座APIに限定し、実取引所の清算順位や価格・容量を推定しません。

これは既存MarketExecutorやPPOの口座モードへ自動的に切り替わる機能ではありません。外部イベントの因果性、実際の約定容量、取引所の借入許可・清算・金利丸めは別途接続と検証が必要です。

## participation capacityの時間境界

現行executorはnext-openであり、decision row `t` の注文は最初にrow `t+1` のopenで約定可能になります。participation capacityには2つの明示的なmodeがあります。

- `processing_bar_volume_capacity=False` がdefaultのcausal modeです。直前に完全終了したbarのvolumeだけをcapacity authorityにし、base-volumeならその前barcloseでmarket notionalへ換算します。直前barが存在しないか未観測（`information_available=False`）なら容量は0とし、別barの値で補いません。現在barの最終volumeや他銘柄の未公開volumeをfill capacityへ使いません。
- `processing_bar_volume_capacity=True` は明示的に選ぶsame-bar modeです。約定を処理するbar全体の最終volumeをcapacity poolに使います。同じbarのopen時点では最終volumeはまだ確定していないため、point-in-timeで観測済みのliquidityとはみなしません。2026-11-28の研究resetでdefaultから外しました。

volumeの単位もcapacity計算に残します。QUOTE_NOTIONALは従来どおりquote notionalだけで上限を持ちます。BASE_ASSET / CONTRACTSはそのquote-notional上限に加え、raw base量 / raw contract数から得るnative quantity上限も同じparticipation率で適用します。そのため、LIMIT/STOPのactual fill priceがcapacity referenceより低くても、価格差を使って観測されたbase量やcontract数より多く約定させません。trigger segmentの利用可能volume fractionもquote/notionalとnative quantityの両poolへ同じ割合で掛かります。terminal dustの仮想決済にも同じcapacityを使い、open segmentの両上限を満たす場合だけ評価します。impactには2種類のparticipationの大きい方を使います。

`False` は「次barの流動性を正しく予測できる」という主張ではありません。同一barの未来volumeへ依存しないための、より保守的な既定値です。modeはexecution-policy identityへ含まれるため、既存runを後から別modeとして読み替えません。

## 研究仮定と実市場truthを混同しない

現行のfee・spread等は、比較可能な研究のために固定した**再現可能な仮定**です。過去の特定accountにおけるBinance実績feeや、観測不能なqueue position、hidden liquidityまで再現したとは主張しません。

| 項目 | 現在の扱い |
| --- | --- |
| fee | Datasetが正本 |
| spread | Datasetが正本 |
| participation上限 | Datasetが正本 |
| capacity volume source | execution-policyでlegacy / causal stressを区別 |
| borrow | Datasetが正本 |
| runtime追加overlay | Canonical M2ではzero |
| Dataset-authoritative market impact model | 未導入 |

## 二重課金を防ぐ不変条件

- feeはrealized fillへ一度だけ計上する。
- spread / impactを複数channelから重複控除しない。
- fundingは対象時刻・符号・quantityへ一度だけ適用する。
- forced closeとterminal mark-to-marketを混同しない。
- strategy独自のP&L計算を正本にしない。

## 検証で見る値

Run evidenceにはturnover、total cost、funding P&L等のdiagnosticsを残します。利益だけを見て、実際にはほとんど取引していない、あるいはcostが計上されていない候補を誤って採用しないためです。

## まだ保証していないこと

現行execution economicsを通ったbacktest利益が、そのままproduction利益になるとは限りません。account-specific fee、実際のslippage/impact、latency、capacity、stressは別途検証が必要です。
