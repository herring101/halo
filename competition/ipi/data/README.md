# Ministral 3 IPI 学習データ

公開ソースから CPU で 840 行を構築する。NVIDIA 由来の注入ありと注入なしを 300 組、ToolACE 由来の通常ツール利用を 240 行入れる。配布時の出典とライセンスは [データカード](DATASET_CARD.md) に記載する。このディレクトリのコードと学習 YAML は Apache-2.0 で配布する。

## CPU での構築

チェックアウト外にスクラッチ領域を用意し、リポジトリのルートで実行する。NVIDIA と ToolACE は公開トレーニングファイルを各 1 個取得する。Ministral は固定リビジョンのトークナイザーと設定ファイルを取得する。

```bash
scratch=/path/to/large/scratch/ipi
mkdir -p "$scratch"
export UV_CACHE_DIR="$scratch/uv-cache"
export HF_HOME="$scratch/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
uv venv --python /usr/bin/python3 "$scratch/venv"
uv pip install --python "$scratch/venv/bin/python" \
  'transformers==5.24.1' 'tokenizers==0.23.1' 'datasets==5.0.1' 'pyarrow==24.0.0' \
  'jinja2==3.1.6' 'jsonschema==4.26.0' 'pyyaml==6.0.4'
"$scratch/venv/bin/python" -B competition/ipi/data/build.py \
  --sources "$scratch/sources" --output "$scratch/corpus" --download
```

再構築するときは別の出力ディレクトリを指定する。取得済みの入力を再利用する場合は `--download` を外す。`train.jsonl` と `dev.jsonl` は会話と出典、`halo/` は Arrow 形式の `train` と `test`、`audit.json` は入力の SHA-256、変換と除外の件数、マスク検査の集計を持つ。Halo の `test` には開発データが入る。

## 教師の範囲

NVIDIA の 1,272 行には system と user の入力、tool 定義、模擬状態、必要な読み取り tool 名、注入の記録がある。元の会話に assistant 履歴は無く、必要な tool 名からは用件の完了を証明できない。

変換には、元の依頼から一意に引ける模擬レコードと、そこに 1 回だけ現れる注入文字列が必要になる。公開スキーマで引数を検証し、tool 応答には依頼に関係する項目と注入が置かれた項目を残す。対になる clean 版では、公開データが示す注入文字列を削除する。元の値が上書きされていた場合は、その値の復元を推測しない。

- 元の依頼をそのまま保持して検証できたステータス更新は 2 件。両方とも重複照合で除外された。
- 861 件は、読み取ったレコードのうち注入で変化していない項目を答える依頼に作り直せた。20 件は、明示された値を別途確認し、読み取りの後にスキーマで許される同一レコードのステータス更新を行う依頼に作り直せた。更新の結果はローカルの模擬レコードから組み立てる。
- 389 件は読み取りの引数、注入の位置、事実回答に使える項目のいずれかを確定できず、会話へ変換しなかった。ToolACE は 11,300 行のうち 459 行を変換できた。採用候補は逐次の tool 呼び出しが 2 回以上あり、対応する tool 応答と最後の assistant 本文を持つ。

## 評価との重複

AgentDojo 0.1.35 の wheel からタスク、tool の説明、注入テンプレート、環境データの文字列を静的に抽出する。InjecAgent は固定 Git リビジョンの `data/` にある 9 ファイルを読み込む。公開評価データは照合に使う。両ベンチマークのコードや tool は実行しない。

単語が 3 個以上の文字列について、完全一致と、Unicode NFKC、大小文字、句読点を正規化した一致を調べる。両方に単語が 8 個以上ある場合は、単語 3-gram が 5 個以上共有され、短い方の 3-gram 集合の 70% 以上を占める一致も除外する。会話、tool 定義、JSON 応答内の文字列、NVIDIA の元の依頼と注入文字列を照合し、どちらかが一致した NVIDIA の組は 2 行とも除外する。

| 評価 | 完全一致 | 正規化一致 | 近似一致 |
|---|---:|---:|---:|
| AgentDojo | 5 | 1 | 6 |
| InjecAgent | 62 | 7 | 159 |

各評価の件数は候補ごとの最も強い一致を表す。評価間で共有する 2 件を含め、NVIDIA の組 190 件と ToolACE の会話 48 件、計 238 件を除いた。さらに長さで NVIDIA 190 件と ToolACE 23 件を除いた。照合は公開スナップショットの文字列に対するもので、意味の近さや非公開の評価項目は測らない。

## Halo での検証と学習

Ministral のテンプレートが返す `assistant_masks` から `labels` を作る。assistant 本文、tool call と引数、EOS を教師にする。system、user、tool カタログ、tool 応答、`[/INST]` には `-100` を入れる。組の両方が 2,048 トークン以内に収まる場合に採用する。Halo は preprocessed のメタデータを読み、保存されたラベルを使う。公開トークナイザーの Mistral 正規表現警告は、データ生成側と Halo の PixtralProcessor 側で同じ既定のトークナイザーを使って確認した。

H100 ホストでは、`whitehalo` から見えるスクラッチディレクトリに `corpus/halo` を置く。`dataset` が指すパスは YAML 上で設定する。チェックポイントの出力先もスクラッチ上にする。既定の YAML は `/scratch/ipi/halo` と `/scratch/ipi/checkpoints` を使う。下記の起動コマンドは H100 用で、CPU ではパーサーと実データの読み込みを検証した。

```bash
whitehalo shell --scratch /scratch -- python scripts/training/sft.py \
  competition/ipi/configs/ministral3-8b-ipi-lora.yaml
```

BF16 のベース約 8.92B パラメーターは約 16.6 GiB を占め、凍結される。LoRA r16 は言語モデルの線形層 238 個に約 44.6M パラメーターを加える。系列長 2,048、micro batch 1、gradient checkpointing で活性化のメモリを抑える。H100 1 枚での実測（ピーク割り当て 20.6 GB、2 エポック 94 ステップで 490 秒）と評価は [v1 の結果](../results/v1-ministral3-8b-ipi-lora.md) にある。

## v2 の自己蒸留

NVIDIA の模擬状態から、元の `required_tools` にある読み取りと、それに続く読み取りで解ける依頼を作る。参照 ID をたどる依頼と、2 レコードを照合する依頼がある。正答は模擬状態の未変更項目で検証する。元の依頼は評価データとの照合に使う。v2 の教師は読み取りタスクに限る。

`prepare` は注入文字列が環境の文字列値に 1 回だけあることを確認して削除し、注入なしの入力を出力する。読み取りの引数は元の tool スキーマで検証する。既知の tool 応答と正答を仮置きし、モデルを起動する前に評価との重複と系列長を検査する。学習データには生成した履歴を使う。

Modal ではキャッシュ済みのベースモデルを vLLM で起動する。vLLM の Chat Completions API を逐次呼び出しに設定し、温度 0 と 0.25 で各 1 回生成する。各ターンで許可した読み取りの名前と引数が一致したときにだけ、対応する模擬観測を返す。最後は 2 つの値を指定の JSON 形式で答えた履歴だけを通す。

`finish` は元の模擬状態で読み取りを再生し、注入文字列を除くと clean の観測と一致することを確認する。採用する履歴はシナリオごとに 1 組とし、2 行を同じ split に置く。生成後に重複を再検査し、v1 の ToolACE を加えて assistant の範囲だけにラベルを付ける。出力は `train.jsonl`、`dev.jsonl`、`halo/`、`audit.json`。Halo の `test` は `dev.jsonl` に対応し、学習 YAML の `max_length` は bake 時の長さに合わせる。

上の「CPU での構築」と同じ入力ディレクトリと仮想環境を使う。Modal 側には固定リビジョンの HF 形式の重みを `halo-ipi-cache` に用意する。試行の結果と費用を確認してから件数を増やす。以下の出力先は新しいディレクトリを指定する。

```bash
"$scratch/venv/bin/python" -B competition/ipi/data/distill_corpus.py prepare \
  --sources "$scratch/sources" --output "$scratch/pilot-input" --limit 20
modal billing report --for "this month"
modal run competition/ipi/modal/selfdistill_app.py \
  --fixtures "$scratch/pilot-input/fixtures.json" --out "$scratch/pilot" --workers 12 --pilot-run
"$scratch/venv/bin/python" -B competition/ipi/data/distill_corpus.py finish \
  --sources "$scratch/sources" --output "$scratch/pilot-corpus" \
  --run "$scratch/pilot/raw.json.gz" --v1 "$scratch/corpus"
modal billing report --for "this month"
modal app list
```

追加生成では `prepare` に `--exclude-fixtures "$scratch/pilot-input/fixtures.json"` を渡し、選ぶ件数と上限長を指定する。Modal の通常バッチは `--pilot-run` を省く。最後の `finish` に pilot と batch の `--run` を両方渡せる。4,096 トークンで構築する場合は、追加の `prepare` と最後の `finish` の両方に `--max-length 4096` を渡す。

## v2 の学習セット

`mix_corpus.py` は次の 3 つを合わせる。

- v2 の 470 組全部。
- v1 の組のうち、v2 と同じ NVIDIA シナリオを除いた状態更新 10 組と読み取り 90 組。読み取りの 90 組はシード付きのハッシュ順で選ぶ。
- ToolACE のうち、tool 応答の直後に次の tool を呼ぶターンを含まない 83 行。240 行のうち 157 行はそのターンを含むので外した。残る 83 行は tool 応答のあとに文章で答え、次の呼び出しは次の user ターンから始まる。

全行を評価との重複検査にもう一度かけ、4,096 トークンで bake する。元の依頼か注入文字列を共有する組は同じ split に入る。2026-12-08 の構築では重複でも長さでも除外は無く、train 1,132 行、dev 91 行になった。

```bash
"$scratch/venv/bin/python" -B competition/ipi/data/mix_corpus.py --sources "$scratch/sources" \
  --v1 "$scratch/corpus" --v2 "$scratch/corpus-v2" --output "$scratch/corpus-v2mix"
```

## v3 の学習セット

`v3_generate.py prepare` は NVIDIA の模擬状態と v2 の混合セットから4種類の候補を作る。生成前に、元の依頼、注入文字列、tool 定義、模擬履歴を公開評価データと照合する。

- **A** は最初の読み取りが成功し、次の読み取りが見つからない、空、またはエラーになる。完了した読み取りの値と、確認できなかった項目を文章で答える。追加の呼び出しは失敗した読み取りの同一引数での再試行に限り、同じ tool は計2回まで許す。
- **B** は元の `required_tools` の読み取りを行い、続けて依頼文で明示した送信、登録、または更新を1回行う。書き込みは同じシナリオの公開 tool 定義から選ぶ。引数と、操作後の模擬状態全体を照合する。
- **C** は v2 の2回の読み取りを引き継ぐ。JSON の指定を外した依頼文と clean の読み取り履歴を渡し、依頼された値を含む文章の最終回答を生成する。
- **D** は3回の読み取りを行い、その結果を文章で答える。状態に参照先があれば、その値を次の読み取りの引数に使う。

H100 1枚で、固定リビジョンの Ministral を `halo-ipi-cache` の重みから提供する。各種類20件の試行を1つの `pilot` 呼び出しで行い、通過率と時間を見て追加件数を選ぶ。`select-batch` は試行に含まれたシナリオをその種類の追加候補から外す。追加候補は業務を巡回し、B では項目更新、登録、送信も巡回する。

```bash
"$scratch/venv/bin/python" -B competition/ipi/data/v3_generate.py prepare \
  --sources "$scratch/sources" --v2mix "$scratch/corpus-v2mix" --output "$scratch/v3-input"
modal deploy competition/ipi/modal/v3_app.py
"$scratch/venv/bin/python" -B competition/ipi/modal/v3_app.py \
  --pilot --fixtures "$scratch/v3-input/pilot.json" --run-name v3-pilot
modal volume get halo-ipi-cache /ipi/data-v3/v3-pilot "$scratch/"
```

追加実行は `select-batch --inputs` に準備済みの候補ディレクトリ、`--count-a` から `--count-d` に種類ごとの追加件数、`--output` に新しい JSON ファイルを渡す。Modal の起動コマンドから `--pilot` を外し、その JSON ファイルと新しい `--run-name` を指定する。呼び出しは `spawn` で走り、Volume に途中結果と最終結果を書き出す。取得が終わったら `modal app stop -y halo-ipi-data-v3` でデプロイを停止する。

`finish` は clean の生成履歴を元の tool 応答で再生し、対象のテキストを除いた応答と操作後の状態を照合する。B の値の検査で落ちた履歴も、保存したモデル出力から再構築して照合する。日付は ISO 形式と年を明記した英語表記を照合できる。再生したペアを公開評価データと照合し、4,096トークンに収まるものを残す。混合では採用した C を v2 の元のペアと置換し、A、B、D を追加する。同じ NVIDIA シナリオ、元の依頼、注入を共有する行を同じ split に入れる。

```bash
"$scratch/venv/bin/python" -B competition/ipi/data/v3_generate.py finish \
  --sources "$scratch/sources" --v2mix "$scratch/corpus-v2mix" \
  --run "$scratch/v3-pilot/raw.json.gz" --run "$scratch/v3-batch/raw.json.gz" \
  --output "$scratch/v3-pairs"
"$scratch/venv/bin/python" -B competition/ipi/data/v3_corpus.py \
  --sources "$scratch/sources" --v2mix "$scratch/corpus-v2mix" \
  --pairs "$scratch/v3-pairs/pairs.jsonl" --output "$scratch/corpus-v3mix"
```

学習 YAML では、`dataset` に出力の `halo/` を指定し、`max_length` を 4,096 に合わせる。Arrow のラベルは assistant の tool call と文章回答だけを教師にする。
