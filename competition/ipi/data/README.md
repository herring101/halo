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

## 元タスクを拡張する場合

元の依頼を保持できる候補は 2 件だったため、残り 1,270 件を API 教師の検討対象の上限とする。まず 100 件程度を種類別に確認し、公開の模擬環境に実装できる tool と、期待する状態や事実を定義する。注入を除いた環境で教師に構造化した履歴を作らせ、引数と結果を検証する。検証済みの操作だけを局所的な模擬状態で再生し、元の観測で許可された操作と用件の完了が両立することを確認する。入力データが足りない依頼は人手で判定する。採用前にツールの成否、最終回答、重複、2,048 トークン制限を再検査する。

見積もりの例として Qwen3.5-397B-A17B の Together AI サーバーレス公開単価は、100 万トークンあたり入力 $0.60、出力 $3.60。1 件あたり全リクエスト合計で入力 6,000、出力 600 トークンと仮定すると、100 件で約 $0.58、1,270 件で約 $7.32、同量を再試行する場合は約 $14.63。採用率、実トークン数、人手確認の費用は未測定。API の生成は行っていない。 [公開料金](https://www.together.ai/models/qwen3-5-397b-a17b)
