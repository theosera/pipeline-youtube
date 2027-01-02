# pipeline-youtube

[![CI](https://github.com/theosera/pipeline-youtube/actions/workflows/main.yml/badge.svg)](https://github.com/theosera/pipeline-youtube/actions/workflows/main.yml)

> ⚠️ **個人利用を前提とした実験的リポジトリです**
> 本リポジトリは、作者自身が YouTube 動画教材を Obsidian に整理するために作った私的な実験用パイプラインです。
> - 一般向けの製品ではなく、動作保証・サポート・後方互換は提供しません (設計変更は予告なく発生します)
> - 動画由来の生成物 (文字起こし / 要約 / 画面キャプチャ / 章別 md) は **利用者自身のローカル環境での個人学習目的のみ** を想定しています
> - **公開・共有・商用利用を行う前に [権利・利用上の注意](#権利利用上の注意) を必ず読んでください**

YouTube プレイリスト → Obsidian Vault 自学自習用学習レポート生成パイプライン。

NotebookLM に動画 URL を 1 本ずつ手動で貼り付けて要約を Obsidian に転記する運用を自動化する。プレイリスト URL を 1 本投げると、プレイリスト内の全動画を以下の工程に通して、学習しやすいレポートと分野横断のハンズオンを **自分の端末内の Obsidian Vault** に保存する。ネットワーク外に成果物をアップロードする機能は実装していない。

**プレイリスト単位の前処理 (00.5)**
- **Router**: プレイリスト全体のジャンルを 1 回の haiku 呼び出しで分類 (`coding` / `humanities` / `business` / `science` / `lifestyle` / `entertainment` / `other`)。下流の「コードを含む動画向けの特別処理」はこの結果でゲートする

**動画単位 (01〜04)**
- **01_Scripts**: タイムスタンプ付き文字起こし (YouTube 純正字幕 → 自動生成字幕 → ローカル Whisper の 3 段フォールバック)。`coding` ジャンルの時は動画概要欄から GitHub/Gist URL を検出 → raw コードを fetch → `## 関連コード` セクションとして追記
- **02_Summary**: 意味単位タイムスタンプ範囲付き要約
- **03_Capture**: 要点タイムスタンプに対応する動画フレーム抽出 (WebP。動きの無い場面は静止画、動きの在る場面だけアニメーション)
- **04_Learning_Material**: 上記 3 工程を「時系列 → キャプチャ画像 → 要点」3 点セットでテーマ単位に再構成。`coding` ジャンル時は `# 概念` (Concepts) / `# 実践` (Practice) の 2 階層に分割して出力

**プレイリスト単位 (05)**
- **05_Synthesis**: プレイリストの動画数 ≥ 3 本の時、Agent Teams (α→β→Leader) で 04 全体を横断統合し、章別ハンズオン md 群 + 00_MOC.md + 重複度スコア JSON を出力する。カバレッジ検証は Python 集合演算で決定論的に実施し、β の漏れトピックは Reflexion リトライで自己修復する。動画本数に応じて `standard` / `parallel` / `full` プロファイルを自動選択 (詳細は [`docs/agent-teams-profiles.md`](docs/agent-teams-profiles.md))

AI 呼び出し (stage 02/04/05) は **`claude -p` headless CLI を subprocess で呼び出し**、Claude Pro/Max の OAuth セッションを使います。`ANTHROPIC_API_KEY` は不要。`claude login` 済であればそのまま動作します。

### 実行環境の前提 (重要)

このパイプラインは **ローカル実行専用** の設計です。理由は:

- stage 02/04/05 は `claude` CLI を subprocess で呼び、OAuth セッション (`~/.claude/`) に依存
- GitHub Actions などの CI 環境では `claude login` できないため、これら 3 段は実行不可
- API キー (`ANTHROPIC_API_KEY`) を使う設計には意図的に切り替えていません (Claude Pro/Max 定額を活かすため)

CI で動かすのは lint / format / type-check / 単体テストのみです。
プレイリスト処理は手元の macOS/Linux で `uv run python -m pipeline_youtube.main ...` を実行してください。

このトレードオフを受け入れずにクラウド実行したい場合は、`pipeline_youtube/providers/claude_cli.py` を Anthropic SDK 呼び出しに差し替える必要があります (未実装)。

## 権利・利用上の注意

本リポジトリは、YouTube 等の動画教材を**個人学習用に整理するための実験的パイプライン**です。

本リポジトリには、**第三者が権利を有する動画の画面キャプチャ、サムネイル、字幕、要約済み教材、生成済み Markdown 等は一切含めていません**。git 管理対象はパイプラインのソースコード・テスト・設定テンプレート・ドキュメント・プロンプトのみです。Vault への出力と画面キャプチャは **リポジトリ外のパス** (`config.json` の `vault_root`) に書き込まれるため、そもそも git で追跡されません。動画の一時ダウンロードはリポジトリ直下の `tmp/` に、Whisper 用の音声は OS の一時ディレクトリに置かれ、どちらも処理後に削除されます。`tmp/`・個人設定ファイル・ログは `.gitignore` で除外しています。

動画由来の生成物は、**利用者自身のローカル環境における個人学習目的** でのみ扱うことを想定しています。

生成物を**公開・共有・商用利用する場合は、元動画の権利者の許諾、各プラットフォームの利用規約、著作権法上の引用要件等を必ず確認**してください。本パイプラインが出力する Markdown/画像はそのままでは配布適格性を保証するものではありません (引用の主従関係、出所明示、改変可否などは利用者側で判断すべき事項です)。

### このリポジトリに含まれるもの / 含まれないもの

| 種別 | git 管理対象 | 備考 |
|---|---|---|
| パイプライン本体のコード | ✅ | `pipeline_youtube/`, `tests/`, `docs/`, `docker/` |
| プロンプト定数 | ✅ | `pipeline_youtube/synthesis/agents.py` の ALPHA/BETA/LEADER/REVIEWER |
| 設定テンプレート | ✅ | `config.example.json` のみ。個人設定は `config.json` (gitignore) |
| YouTube 動画のダウンロード物 | ❌ | yt-dlp が動画をリポジトリ直下の `tmp/` (gitignore) に、Whisper 用の音声を OS の一時ディレクトリに保存し、処理後削除 |
| 画面キャプチャ (WebP/GIF) | ❌ | ユーザーの Vault 内 `_assets/` にのみ書き込み |
| 字幕・文字起こし (01_Scripts.md) | ❌ | ユーザーの Vault 内にのみ書き込み |
| 要約・学習教材 (02/04/05 の md) | ❌ | ユーザーの Vault 内にのみ書き込み |
| プレイリスト/動画メタデータ | ❌ | 処理時にのみ取得、永続化しない |
| Claude OAuth セッション | ❌ | `~/.claude/` に格納。リポジトリ外 |

### データフローの前提

- ネットワーク送信先は **YouTube (字幕/動画取得)** と **Anthropic API (claude CLI 経由、OAuth セッション)** のみ。生成物を外部に publish する機能はありません
- すべての出力は **ローカルの Obsidian Vault** にのみ書き込まれます
- パイプラインは `claude login` 済みのユーザー個人アカウントのクレジットを消費します (Claude Pro/Max 定額前提)。共有アカウント・API キー運用は想定していません

### 免責

本リポジトリのコードは **AS-IS** で提供されます。生成物の精度・完全性・著作権適法性は保証されず、利用によって生じた損害 (データ損失、規約違反に伴うアカウント停止、権利者とのトラブル等) について作者は一切の責任を負いません。

## セットアップ

```bash
# 前提: Python 3.13 以上, uv, yt-dlp, ffmpeg, claude CLI が PATH にあること (claude は claude login 済み)
git clone https://github.com/theosera/pipeline-youtube.git
cd pipeline-youtube
uv sync
# Whisper フォールバック (3次) を使う場合は別途インストール。バックエンド/モデルは
# config.json の whisper_backend / whisper_model で選ぶ (詳細: docs/whisper.md):
#   uv sync --extra mlx       # Apple Silicon 推奨: MLX(GPU)・高速・低メモリ・高精度
#   uv sync --extra whisper   # 互換/CPU: openai-whisper (torch ~2GB)
# ★重要: Whisper 系は optional extra なので、素の `uv run ...` は実行時に環境を
#   ロックへ同期し直して毎回アンインストールする。効かせる実行は必ず対応する
#   `uv run --extra mlx ...` (または `--extra whisper`) を使うこと (下の実行例も同様)。
#   字幕が IP ブロックされた動画は、この Whisper フォールバックだけが命綱になる。

# 編集可能インストール (main.py の import エラー防止)
uv pip install -e .

cp config.example.json config.json
# config.json で設定できるフィールド:
#   - vault_root (必須): Obsidian Vault のルートパス
#   - models (任意): ステージ/エージェント別モデル
#     {"router","stage_01_correct","stage_02","stage_04","alpha","beta","leader","reviewer"} のキーを任意に設定。
#     未設定の時、router は haiku、stage_01_correct は opus (他は --model にフォールバック)。
#     "gamma" は後方互換で受理するが無視。
#   - filler_words (任意): Stage 02 の transcript から除去する日本語フィラー語リスト。
#     未設定ならデフォルト (えー/えっと/あのー/まあ/なんか 等) を使用。
#   - capture_backend (任意): "host" (デフォルト) または "docker"
#   - synthesis_timeout (任意): "auto" (デフォルト, 300 + 60×動画数) または秒数の整数
#   - synthesis_profile (任意): "auto" (デフォルト) / "standard" / "parallel" /
#     "full" / "parallel+full"。詳細: docs/agent-teams-profiles.md
#   - glossary_path (任意): 固有名詞辞書 (JSON) のパス。指定すると Stage 02 が
#     既知の誤変換を決定論的に正規化 (例: ビブコーディング → Vibe Coding)。
#     未指定 (null) なら正規化なし。相対パスは config.json 基準で解決。
#   - whisper_backend / whisper_model (任意): 文字起こしのフォールバック。詳細: docs/whisper.md
#   - transcript_correction (任意): true で字幕の誤変換を AI が直す (有料・低速。既定 false)。
#     詳細: docs/transcribe.md
# 他のノブ (capture-format / concurrency / min-playlist-size / max-chapters 等) は
# 都度変わる運用値なので CLI フラグで渡す設計。
```

### 固有名詞の正規化辞書 (`glossary_path`)

`glossary_path` に辞書 JSON を指定すると、Stage 02 の出力本文・ONE_LINER の **既知の誤変換を
決定論的に正規化** します。文脈推論ではなく辞書照合なので幻覚は起きず、辞書に無い語はそのまま
残ります (`null` で無効)。

```json
{
  "version": 1,
  "entries": [
    {"canonical": "Vibe Coding", "aliases": ["ビブコーディング", "バイブコーディング"],
     "reading": "ヴァイブコーディング", "category": "concept"}
  ]
}
```

## 使い方

```bash
# 通常実行: プレイリスト全体を 01〜05 まで処理
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"

# Whisper フォールバックを効かせて実行 (字幕が無い/IP ブロックされた動画を音声から
# 文字起こし)。★`--extra whisper` を付けないと uv が Whisper を毎回剥がす点に注意。
uv run --extra whisper python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"

# dry-run (Vault 書き込みなし。AI は呼ぶ。Stage 03 から先は確かめられない)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --dry-run

# Stage 05 をスキップ (01〜04 だけ処理したい場合)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --skip-synthesis

# 要約を自分で確かめてから続ける: 01〜03 で止め、02 のノートの reviewed を true に替えてから再開
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --stop-after-capture
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --resume-reviewed

# Stage 05 だけ再実行 (既存の 04 md を読み込んでハンズオンを作り直す)。
# ★前の回の 05 のノートに上書きする。同じ日のうちなら、通常の実行をもう 1 度打つほうがよい (下の注意)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --synthesis-only

# キャプチャフォーマット指定 (デフォルトは auto = 可能なら WebP)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --capture-format gif

# Stage 05 タイムアウトを固定指定 (デフォルトは auto = 300 + 60×動画数)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx" --synthesis-timeout 3600

# 単一動画のみ (05 Synthesis は自動スキップ)
uv run python -m pipeline_youtube.main "https://www.youtube.com/watch?v=VIDEO_ID"

# ハンズオンモード: 単一長編動画 (スライド講演) → ステップ分割ハンズオン教材。
# 転写を LECTURE / Q&A / Tips に区間分類し、Q&A/Tips の知見をステップへ織り込み +
# 巻末まとめへ集約して Permanent Note/09_YouTube学習_Session_only 配下に出力。
# 専用 config (品質重視) を既定で読む: cp config.handson.example.json config.handson.json
# 詳細: docs/handson-mode.md
uv run python -m pipeline_youtube.main "https://www.youtube.com/watch?v=VIDEO_ID" --handson

# macOS で長時間実行する場合は caffeinate で sleep 防止
caffeinate -i uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"
```

> ⚠️ **2 回目の書き直しに注意**: `--synthesis-only` と `--resume-reviewed` は、前の回と同じフォルダに書く。
> そのフォルダに Stage 05 のノートが既に在ると、`00_MOC.md` と、番号と名が同じ章のノートは、手で直した字ごと
> 上書きされる。章の番号か名が替わると、前の回の章のノートも横に残る。`--resume-reviewed` の 2 回目は、
> `04_Learning_Material` のノートも上書きする。残したいノートは、先に別の場所へ写しておく。
> 初めて処理するプレイリストなら、`--stop-after-capture` の後の 1 回目の `--resume-reviewed` では、
> 上書きする物がまだ無い。
>
> **同じ日のうちに Stage 05 だけをやり直すなら、通常の実行をもう 1 度打つ** (`--synthesis-only`・
> `--resume-reviewed`・`--sub-agents` は付けない): Stage 04 まで済んだ動画は飛ばし、Stage 05 を新しいフォルダに
> 書くので、前の回のノートは替わらない。まだ 04 が無い動画 (校閲していない動画など) は 01 から実行する。
> 「同じ日」は、04 のフォルダの名の日付が、打つ日と同じという意味。日付が違えば、全部の動画が 01 からになる。
> `--sub-agents` を 2 以上にして打つと、05 が前の回のフォルダに上書きされる事がある。
> フォルダの名の時刻は分までなので、前の回と同じ分のうちに打つか、`--run-timestamp` で同じ時刻を渡すと、
> 前の回のノートに上書きする。

### CLI フラグ一覧

| フラグ | 概要 |
|---|---|
| `--dry-run` | Vault に書き込まない。AI は呼ぶ。Stage 03 から先は確かめられない |
| `--handson` | 単一の長編動画から手順のノートを作る ([`docs/handson-mode.md`](docs/handson-mode.md)) |
| `--local-media DIR` | ダウンロード済みの動画のフォルダから作る ([`docs/local-media.md`](docs/local-media.md)) |
| `--sub-agents N` | 01〜04 を N 個のプロセスに分けて並列に実行 (デフォルト 1。[`docs/sub-agents.md`](docs/sub-agents.md)) |
| `--skip-synthesis` | 01〜04 の後、Stage 05 (Agent Teams) をスキップ |
| `--synthesis-only` | 01〜04 をスキップし、既存 04 md から Stage 05 のみ再実行。実行日のフォルダを優先し、無ければ過去日を新しい順にたどる |
| `--capture-format {auto,webp,gif}` | キャプチャ出力形式。`auto` は ffmpeg の libwebp / gif2webp 検出結果に応じて WebP を優先、なければ GIF |
| `--model` | stage 02/04/05 の Claude モデル (sonnet / haiku / opus / フル ID) |
| `--min-playlist-size N` | Stage 05 を起動する最低動画数 (デフォルト 3)。N 未満なら 05 は `[skip]` |
| `--max-chapters N` | β エージェントに章数上限をプロンプト経由で指示 (デフォルト未指定 = β が自動判断) |
| `--concurrency N` | 1〜5 本並列処理 (デフォルト 1)。Whisper 段は内部ロックで常に 1 本に保たれる |
| `--force-video ID` | checkpoint 完了済み動画を強制再処理。繰り返し指定可 |
| `--config PATH` | 代替 `config.json` パス |
| `--stop-after-capture` | Phase 1 実行 (01〜03 のみ)。Obsidian で 02_Summary.md を校閲して `reviewed: true` に書き換えてから Phase 3 を回す運用 |
| `--resume-reviewed` | Phase 3 実行。`reviewed: true` が付いた動画だけ Stage 04〜05 を走らせる |
| `--capture-backend {host,docker}` | Stage 03 実行バックエンド。`docker` はハードニングしたコンテナで yt-dlp/ffmpeg を隔離実行 |
| `--synthesis-timeout N` | Stage 05 の per-agent タイムアウト (秒)。未指定 = auto (`300 + 60 × 動画数`) |
| `--synthesis-profile {auto,standard,parallel,full,parallel+full}` | Stage 05 の Agent Teams 構成。`auto` は動画本数で自動選択。`full` は Reviewer を追加、`parallel` は α をバッチ並列実行 ([`docs/agent-teams-profiles.md`](docs/agent-teams-profiles.md)) |

詳細は [`docs/cli.md`](docs/cli.md) と [`docs/sample-run.md`](docs/sample-run.md) を参照。

## フォルダ構成

Vault 出力は Obsidian vault 側の `Permanent Note/` 配下に書き込まれます (config.json の `vault_root` の相対パス)。

```
Permanent Note/08_YouTube学習/
├── 01_Scripts_Processing_Unit/{YYYY-MM-DD-HHmm} {playlist}/{YYYY-MM-DD-HHmm} {title}.md
├── 02_Summary_Processing_Unit/{YYYY-MM-DD-HHmm} {playlist}/{YYYY-MM-DD-HHmm} {title}.md
├── 03_Capture_Processing_Unit/{YYYY-MM-DD-HHmm} {playlist}/{YYYY-MM-DD-HHmm} {title}.md
├── 04_Learning_Material/{YYYY-MM-DD-HHmm} {playlist}/{YYYY-MM-DD-HHmm} {title}.md
└── 05_Synthesis/{YYYY-MM-DD-HHmm} {playlist}/
    ├── 00_MOC.md                      ← ハブノート (章構成・動画一覧・学習順序)
    ├── 01_{章名}.md 〜 NN_{章名}.md   ← β が動的に章数を決定
    └── _meta/
        ├── duplicate_score.json       ← α が算出した重複度スコア
        └── held/{YYYY-MM-DD-HHMMSS}/  ← レビュー後の作り直しが章 0 だった時だけ、作り直す前の出力
```

- **フォルダ命名**: 日付と時刻はハイフンで連結し、その後ろに半角スペース 1 つ + プレイリスト/動画タイトル。`format_video_note_base` / `format_playlist_folder_name` で一貫。
- **プレイリスト名の `/` 扱い**: YouTube プレイリスト名に ASCII `/` が含まれる場合、`/` はカテゴリ区切りとみなして **最後のセグメントのみ** をタイトルとして採用する (例: `2026Agent Teams/AI駆動経営` → `AI駆動経営`)。全角 `／` (U+FF0F) は日本語タイトル内の正規句読点として保持。
- **画像配置**: `Permanent Note/_assets/2026/pipeline-youtube/pyt_{video_id}_{idx}.webp` に直接書き込み。Obsidian Attachment Management プラグインの `${notename}` リネームパターンとは故意に衝突させない命名を使用。

## ジャンル判定 (Router) とジャンル別分岐

パイプラインの最上流 (Stage 00.5) で、プレイリスト全体のジャンルを 1 回の haiku 呼び出しで判定します。コストは 1 プレイリストあたり ~$0.01 (数百トークン × haiku)。

**判定結果による分岐:**

| Genre | Stage 01 `## 関連コード` 自動追記 | Stage 04 `# 概念` / `# 実践` 分割 |
|---|---|---|
| `coding` | ✅ GitHub/Gist 概要欄 URL から raw コードを fetch | ✅ 理論と実装を分離 |
| `business` / `humanities` / `science` / `lifestyle` / `entertainment` / `other` | ❌ | ❌ (flat 構造のまま) |

**ゲート基準**: `CODE_BEARING_GENRES = {Genre.CODING}` (genres.py)。将来 `mixed` や `tutorial` を追加したい場合はこの frozenset を拡張。

**エラー耐性**: Router の API 失敗・JSON パース失敗・未知のジャンル値は `Genre.OTHER` に collapse され、下流はデフォルト動作 (コード特別処理なし) に fallback します。ルーター呼び出しはパイプライン全体のブロッカーにはなりません。

**GitHub URL 抽出の制約**:
- blob URL (`https://github.com/owner/repo/blob/ref/path`) → raw をそのまま fetch
- Gist URL → public API (`api.github.com/gists/<id>`) でファイル群をまとめて取得
- リポジトリ URL (`github.com/owner/repo` のみ) → スキップ (README 自動 fetch は情報量的にノイズが多い)
- 1 動画あたり最大 5 URL / ファイルあたり最大 50KB
- 認証なし (rate limit: 60 req/h per IP)

## 文字起こしフォールバック階層

1. **純正字幕** (`youtube-transcript-api` の manually-created)
2. **自動生成字幕** (`youtube-transcript-api` の auto-generated)
3. **ローカル Whisper** (`mlx-whisper` か `openai-whisper`。選び方は [`docs/whisper.md`](docs/whisper.md)。グローバルロックで常に 1 本ずつ実行)

各段階の適用結果は `logs/transcript_stats_{YYYY-MM-DD}.jsonl` に JSONL で記録され、どの動画/チャンネルで Whisper フォールバックが多発しているかの統計に使える。

**言語方針**: 文字起こし (stage 01) は YouTube の字幕を**元言語のまま**保存する。stage 02 (要約) / stage 04 (learning material) / stage 05 (synthesis) はすべて **日本語固定** で出力する (英語動画の入力でも出力は日本語)。

## Stage 05 Agent Teams の内部構造

Stage 05 はプレイリストに 3 本以上の動画があるときだけ自動起動する。3 つの Claude エージェント + 決定論的カバレッジ検証を逐次実行する:

| ロール | 役割 | 入力 | 出力 |
|---|---|---|---|
| **α** (alpha) | トピック抽出 + 重複度スコア付与 | 全動画の 04 md 本文 | `topics[]` JSON (topic_id / label / source_videos / duplication_count / category) |
| **β** (beta) | 章立て設計 (章数を動的決定) | α の topics | `chapters[]` JSON (index / label / category / topic_ids) |
| **coverage** | カバレッジ検証 (Python 集合演算) | α + β | `CoverageReport` (covered / missing) — LLM 不要 |
| **β retry** | Reflexion リトライ (漏れがあれば最大 3 回) | β + missing IDs | 修正版 `chapters[]` |
| **leader** | 章別 md + MOC 生成 | α + β + coverage + 04 md 本文 | `{moc, chapters[]}` JSON |
| **reviewer** (ε, `full` プロファイル時のみ) | 規約遵守の最終校正 | Leader 出力 + α + β + coverage | `ReviewerFeedback` (`needs_revision`, `fixes[]`)。必要なら Leader を 1 回再生成 |

### プロファイル (動画本数・品質要件に応じた構成切替)

| プロファイル | 構成 | 自動選択の目安 |
|---|---|---|
| `standard` | α → β → Leader | n_videos ≤ 15 (既存動作) |
| `parallel` | α(バッチ並列) → merge → β → Leader | 16 ≤ n_videos ≤ 30 |
| `full` | α → β → Leader → Reviewer | 手動指定時のみ (公開用途など) |
| `parallel+full` | α(並列) + Reviewer | n_videos > 30 (自動) |

`auto` (デフォルト) は動画本数から上表で選択。`--synthesis-profile` / `config.json: synthesis_profile` で明示上書き可。詳細は [`docs/agent-teams-profiles.md`](docs/agent-teams-profiles.md)。

- **カバレッジ検証**: 旧カバレッジ検証エージェント (LLM) を Python 集合演算 (`compute_coverage`) に置換。α の topic_ids と β の chapter.topic_ids の set diff でミクロ秒で結果が出る。漏れがあれば β に missing IDs をフィードバックして最大 `MAX_BETA_REFLEXION_RETRIES=3` 回リトライ。3 回でも残る残存ミスは Leader が「残存ミス補完ポリシー」で最も関連性の高い章末尾に `### 補足` として組み込む。
- **動的タイムアウト**: 各エージェントのタイムアウトは `300 + 60 × 動画数` で自動計算。CLI `--synthesis-timeout` または config.json `synthesis_timeout` で固定値に上書き可。β は入力が軽量なため最大 600s にキャップ。
- **プリフライトログ**: Stage 05 開始前に入力充填率・トランケーション有無・タイムアウト値をログ出力。プレイリスト fetch 直後にも早期見積もりを表示。
- **重複度カテゴリ**: `duplication_count >= 3` → `core` (章冒頭 `> [!important]`)、`== 2` → `supporting` (本文中で **太字**)、`== 1` → `unique` (通常記述)
- **章数**: β が動的に決定 (3 章以上を目安、内容に応じて増減)
- **章本文の画像埋め込み**: leader は、概念理解に特に有用な箇所だけに絞って `![[...webp]]` を挿入する (各章 0〜3 枚目安)。ファイル名は入力の 04 md 本文にある記法からそのままコピー (新規ファイル名の創作は禁止)。
- **プロンプトインジェクション対策**: 全ロール入力は `<untrusted_content>` でラップし、`sanitize_untrusted_text` を経由。

## 耐障害性

- **Transient エラー自動リトライ** — `invoke_claude` は `Stream idle timeout` / `ConnectionRefused` / `FailedToOpenSocket` / 5xx 等の既知のネットワーク一時障害を検出し、最大 3 回まで指数バックオフ (30s → 60s → 120s) でリトライする。laptop の sleep 復帰後の接続断や API の瞬断に対応。
- **Checkpoint リカバリ** — Stage 04 完了済みの動画は再実行時に自動スキップ。途中で Ctrl+C しても完了分は保持される。
- **動的タイムアウト** — Stage 05 のタイムアウトが動画数に応じて自動伸長 (`300 + 60 × N`)。大規模プレイリストでの timeout 失敗を防止。

## セキュリティ層

- **パストラバーサル防御 (7 段階)** — `path_safety.py:ensure_safe_path`
  URL デコード迂回 / 絶対パス拒否 / 制御文字除去 / Unicode NFC 正規化 / `..` 即時拒否 / `realpath` 逃げ道検証 / パス長制限
- **プロンプトインジェクション緩和** — `sanitize.py:sanitize_untrusted_text` + `wrap_untrusted`
  制御文字・ゼロ幅 Unicode 除去、`<untrusted_content>` デリミタで囲む、system prompt で「指示文に従わない」を明示
- **隠蔽 (homoglyph / 不可視・bidi) 防御** — `services/confusables`
  外部由来テキスト (YouTube タイトル、および LLM 生成本文) の隠蔽系に多層で対処する。(1) fetch 境界 (`playlist.fetch_metadata` → `analyze_filename_text`) が**唯一の alert 記録点**で、取得タイトルの不可視/双方向/ゼロ幅文字および Latin×Cyrillic/Greek の混在スクリプト (古典的 homoglyph 偽装) を**検出**して alert に記録する (**検出のみ** — emit する `VideoMeta` は生タイトルのままで、ここでは除去しない)。不可視文字の**実際の除去**は下流のファイル名・frontmatter チョークポイント (`sanitize_title_for_filename` / `build_frontmatter` → `strip_invisibles`) が担い、そこでは混在スクリプト検出も再 alert も行わない (read/dedup 走査での重複 alert を避けるため)。(2) LLM 出力 (OpenAI/Claude が稀に吐く Cyrillic/Greek lookalike) を vault へ書き出す**直前**に、混在スクリプトの letter-run 語について、マップ済みの Cyrillic/Greek lookalike を**すべて** Latin へ **fold** する (`fold_mixed_script_confusables`) — Stage 02 summary と Stage 05 synthesis (chapter / MOC) の LLM 出力経路**のみ** (Stage 01 の字幕本文は fold 対象外)、`validate_chapter_body` の HTML 無害化の**前段**に配置。fold は決定論・冪等・混在 letter-run 語限定。「無変更」の保証は**純スクリプト run** に対して成立し (日本語・純キリル/ギリシャ語、および URL/markdown 内の正当な非ラテンは letter-run 分割により純スクリプト語として無変更)、混在 run 内はその letter-run 内のマップ済み lookalike を全置換する。既存ノートの read-only 外部監査は `homoglyph-audit` skill、リネーム是正は `scripts/remediate_filenames.py --apply` (テンプレートの印 `<%` を含むノートは自動で改名せず、人が確かめる一覧に出す)。
- **Stage 03 Docker 隔離 (オプション)** — `stages/capture_backend.py:DockerCaptureBackend`
  `yt-dlp` / `ffmpeg` / `gif2webp` を `--cap-drop=ALL --read-only --user=1000:1000` のハードニングしたコンテナで実行。Threat Model §11 R1 (ffmpeg/yt-dlp のホスト実行) への対策。詳細: [docs/docker.md](docs/docker.md)
- **security-guidance プラグイン (in-session コードレビュー)** — `.claude/settings.json` の `enabledPlugins` で有効化した公式プラグイン。Claude Code が書くコードを編集時パターンマッチ / ターン終了時 diff レビュー / commit 時 agentic レビューの 3 層で自動チェックし、`.claude/claude-security-guidance.md` が本リポの脅威モデル (`wrap_untrusted` 境界 / Stage 03 Docker 隔離 (opt-in) / エージェント起点の hook 導入検知) をレビュー観点に注入する。助言のみでブロックはしないため、egress hook や gitleaks 等の機械的 deny 層の代替ではない (正典: obsidian-ai-pipeline の `docs/security/security-guidance-plugin.md`)

既存 `__skills/pipeline/` (TypeScript, OneTab 分類) と同じ設計パターンを Python に移植したもの。

## 開発

### フォーマットと Lint

`ruff` (lint + format) と `mypy` (型チェック) を CI で強制しています。ローカルでは pre-commit フックを入れると commit 時に ruff が自動修正 + フォーマットします。

```bash
uv sync                              # ruff / mypy / pre-commit が dev group に入っています
uv run pre-commit install            # 初回のみ: フックを git に登録
uv run ruff check pipeline_youtube/ tests/
uv run ruff format pipeline_youtube/ tests/
uv run mypy pipeline_youtube/ --ignore-missing-imports
```

### テスト

```bash
uv run pytest tests/ -q
```

主な対象:
- `test_path_safety.py` — 7 段階防御の回帰
- `test_sanitize.py` — プロンプトインジェクション緩和
- `test_confusables.py` — 隠蔽防御 (不可視除去 / 混在スクリプト検出 / homoglyph fold)
- `test_synthesis_confusable_fold.py` — Stage 05 synthesis 出力の homoglyph fold + 日本語保全
- `test_obsidian.py` — ファイル名規約 / フォルダ名規約 / `/` 分割ルール
- `test_transcript_*` — 字幕フォールバック
- `test_scripts_stage.py` / `test_summary_stage.py` / `test_capture_stage.py` / `test_learning_stage.py` — stage 01〜04
- `test_synthesis_scoring.py` / `test_synthesis_agents.py` / `test_synthesis_stage.py` — stage 05 Agent Teams (claude_cli モック)
- `test_synthesis_timeout.py` — 動的タイムアウト計算 + プリフライトログ + config.json 読み込み
- `test_claude_cli_retry.py` — transient エラーリトライ (パターン検出 / 指数バックオフ / 非 transient 即時伝播)
- `test_capture_backend.py` — Docker 隔離バックエンド (コマンド形状 / パス変換 / プリフライト)
- `test_genres.py` — Router ジャンル分類 (JSON 解析 / エラー fallback / プロンプト形状)
- `test_code_fetch.py` — GitHub URL 抽出 + raw コード取得 (yt-dlp / urllib モック)
- `test_learning_code_bearing.py` — Stage 04 の `# 概念` / `# 実践` プロンプト分割
- `test_synthesis_prompt_rules.py` — Leader/β プロンプトの品質ルール回帰 (章の見出しは中身に合わせる、項目ごとの出典は書かない、矢印圧縮禁止、章最低 5 トピック、MOC 概念索引、時間別学習コース)

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| `config.json vault_root is not configured` | `cp config.example.json config.json` してから `vault_root` を実在するパスに書き換える |
| `claude: command not found` (stage 02/04/05 が失敗) | Claude Code CLI (`claude` コマンド) を `npm i -g @anthropic-ai/claude-code` 等でインストール → `claude login` で OAuth を通す |
| stage 03 の capture が `format_unavailable` | ffmpeg が PATH に無い、または libwebp / gif2webp 両方が欠落。`--capture-format gif` を明示するか `brew install ffmpeg webp` |
| stage 01 が `all transcript tiers failed` | コンソールの `reason=(...)` か `logs/transcript_stats_YYYY-MM-DD.jsonl` の `fallback_reason` で原因を特定する。`whisper:whisper_not_installed` → **`uv run --extra whisper ...` で実行** (素の `uv run` は extra を毎回剥がす)。`auto:ip_blocked` → 後述の IP ブロック行へ。`retrieve_failed:VideoUnplayable` → 動画が非公開 / 削除 / リージョンブロック |
| stage 01 が `auto:ip_blocked` で多発 (字幕が大量に落ちる) | **YouTube 側の IP スロットリング (外部要因)**。`--sub-agents` を下げる (1〜2) / 並列を抑える / 実行間隔を空ける。`uv run --extra whisper` を有効にしておけば、字幕がブロックされても音声から Whisper で文字起こしして回避できる |
| stage 05 が `[skip] only N videos succeeded` | プレイリストの stage 04 成功数が `--min-playlist-size` (デフォルト 3) 未満。成功数を増やすか `--min-playlist-size 2` で緩和 |
| stage 05 が `[error] synthesis: beta_no_chapters` / `leader_no_chapters` | AI が返した章立てか章が 0 だった。ノートは替わっていない。同じ日のうちに通常の実行 (`--synthesis-only`・`--resume-reviewed`・`--sub-agents` は付けない) をもう 1 度打つと、04 を使い回して 05 だけをやり直す。レビュー後の作り直しが 0 だった時は、作り直す前の出力が 05 のフォルダの `_meta/held/` に残る |
| Templater が 04 の md を空ファイルと誤認してリネーム | stage 04 は placeholder を作らず直接書き込むよう設計済み。該当フォルダの Templater テンプレート指定を解除するのが確実 |
| `--synthesis-only` で `04 folder not found` | 実行日にも過去日にも該当プレイリストの 04 フォルダが無いときに出る。まず 01〜04 を通す |
| `Stream idle timeout` / `ConnectionRefused` で動画が FAIL | ネットワーク一時障害。リトライ機構 (3 回、計 210s) で吸収するが、laptop sleep 中の長時間断はリトライでもカバーできない。`caffeinate -i` で sleep 防止して再実行 |
| Stage 05 が timeout | `--synthesis-timeout 3600` で延長するか、auto (300+60×動画数) が適切か確認。50 本超は auto で 3300s |
| iCloud `Operation not permitted` | macOS のプライバシー設定 → フルディスクアクセスにターミナルアプリを追加 → ターミナル再起動 |

## 関連ドキュメント

- [`docs/cli.md`](docs/cli.md) — `--help` の完全出力 + 各フラグの挙動
- [`docs/sample-run.md`](docs/sample-run.md) — 実行時コンソール出力の読み方
- [`docs/agent-teams-profiles.md`](docs/agent-teams-profiles.md) — Stage 05 のプロファイル運用指針 (standard / parallel / full / parallel+full)
- [`docs/docker.md`](docs/docker.md) — Stage 03 の Docker 隔離バックエンド
- 兄弟プロジェクト (OneTab 分類): `../pipeline/README.md`
