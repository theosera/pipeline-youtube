# CLI リファレンス

`pipeline-youtube` コマンドの全フラグ一覧と挙動です。

## `--help` 出力

```
Usage: python -m pipeline_youtube.main [OPTIONS] [URL]

  Process a YouTube playlist or single-video URL end-to-end.

Options:
  --dry-run                       Do not write to vault; print to stdout only.
  --local-media DIRECTORY         Build hands-on from a LOCAL folder of the
                                  playlist's video files (fully offline — no
                                  YouTube access). Stage 01 transcribes each
                                  file with Whisper (run with --extra
                                  whisper); Stage 03 captures from it. URL
                                  becomes optional. Name files with the
                                  11-char video_id, e.g. yt-dlp
                                  '%(id)s.%(ext)s' or 'Title [%(id)s].mp4'.
                                  See docs/local-media.md.
  --handson                       Build a step-by-step hands-on tutorial from
                                  ONE long-form talk video URL (slide-based
                                  presentation). Classifies the transcript
                                  into lecture / Q&A / tips segments, weaves
                                  the Q&A/tips insights into the step notes
                                  plus a final summary, and writes per-step
                                  notes + MOC under 'Permanent
                                  Note/09_YouTube学習_Session_only' (same unit
                                  layout as 08). Reads config.handson.json by
                                  default (--config overrides). See
                                  docs/handson-mode.md.
  --concurrency INTEGER RANGE     Videos in parallel (1-5, default 1).
                                  [1<=x<=5]
  --sub-agents INTEGER RANGE      Run stages 01-04 as N parallel sub-agent
                                  processes, each owning a contiguous slice of
                                  the playlist (remainder on the last shard);
                                  Stage 05 runs once afterwards. Default 1 =
                                  original single-process flow. Opt in with
                                  e.g. --sub-agents 3. See docs/sub-agents.md.
                                  [default: 1; 1<=x<=8]
  --skip-synthesis                Skip stage 05 after 01-04 finish.
  --synthesis-only                Skip stages 01-04 and re-run only stage 05
                                  against existing 04 md files. Prefers this
                                  run's date, then falls back to earlier days
                                  (newest first).
  --force-video TEXT              Force reprocess specific video IDs even if
                                  checkpoint shows complete. Repeatable.
  --capture-format [auto|webp|gif]
                                  Capture output format. Default auto picks
                                  WebP when possible.
  --model TEXT                    Claude model alias for stages 02/04/05
                                  (sonnet, haiku, opus, or full ID).
  --min-playlist-size INTEGER RANGE
                                  Skip stage 05 when fewer than N videos
                                  succeed (default 3).  [default: 3;
                                  1<=x<=100]
  --max-chapters INTEGER RANGE    Cap β's chapter count via prompt constraint.
                                  Unset = let β decide.  [1<=x<=30]
  --config PATH                   Override config.json path.
  --stop-after-capture            Phase 1: run stages 01-03 and stop. User
                                  reviews Stage 02 in Obsidian, flips
                                  frontmatter `reviewed: true`, then runs
                                  again with --resume-reviewed.
  --resume-reviewed               Phase 3: skip stages 01-03; only process
                                  videos whose 02_Summary.md frontmatter has
                                  `reviewed: true`. Runs stages 04 and 05 on
                                  the filtered set.
  --capture-backend [host|docker]
                                  Stage 03 execution backend. 'host' (default)
                                  runs yt-dlp/ffmpeg directly. 'docker' runs
                                  them inside the hardened pipeline-youtube-
                                  capture image — build it first via `docker
                                  build -f docker/Dockerfile.capture -t
                                  pipeline-youtube-capture:latest .`.
                                  Overrides config.json.
  --synthesis-timeout INTEGER RANGE
                                  Per-agent timeout for Stage 05 in seconds.
                                  Default: auto (300 + 60 × video_count).
                                  Overrides config.json.  [x>=60]
  --synthesis-profile [auto|standard|parallel|full|parallel+full]
                                  Agent Teams composition for Stage 05. 'auto'
                                  (default) picks 'standard' (≤15 videos),
                                  'parallel' (16-30), or 'parallel+full'
                                  (>30). 'full' adds a Reviewer pass.
                                  Overrides config.json.
  --help                          Show this message and exit.
```

## フラグ詳細

### 入力関連

- **`URL`** (引数): YouTube プレイリスト URL (`.../playlist?list=...`) または単一動画 URL (`.../watch?v=...`)。省略時は usage を表示して exit 2。

### 実行モード

- **`--dry-run`**: Vault への書き込みを行わない。通常のプレイリスト実行では、**AI (ジャンル判定と Stage 02) を呼ぶので利用枠を使う**。生成した本文は画面に出ない。ノートを書かないため Stage 03 と 04 は読むファイルが無くて失敗し、Stage 05 には進まない。確かめられるのは、設定・字幕の取得・要約の呼び出しまで。 `config.json` の `vault_root` 存在チェックは依然必要。
- **`--skip-synthesis`**: 動画単位の 01〜04 のみ実行。プレイリスト単位の Stage 05 はバイパス。
- **`--synthesis-only`**: 既存の `04_Learning_Material/*.md` を読み込み、Stage 05 のみ再実行。α/β/leader の章立てを作り直したいときに使う。フォルダ探索は `--resume-reviewed` と同じ順序 (**当日 (新しい順) → それ以前の日 (新しい順)**) なので、**前日以前に作った素材でも `--run-timestamp` を渡し直す必要はない**。当日のフォルダがあれば常にそちらが優先される (制作時の日付が最優先)。当日以外を採用したときは `(resuming from '<folder>', a run on YYYY-MM-DD)` を表示する。該当するフォルダが 1 つも無ければ `click.UsageError` で exit。
- **`--local-media DIRECTORY`**: ダウンロード済みの動画のフォルダから作る。YouTube にはアクセスしない。文字起こしは Whisper だけなので `uv run --extra mlx` か `--extra whisper` が要る。詳細は [`local-media.md`](local-media.md)。
- **`--stop-after-capture`**: Phase 1 実行。Stage 01〜03 を動画単位で完了させて停止する。続けてユーザーが Obsidian 上で 02_Summary.md を校閲し `reviewed: true` に書き換える運用向け。
- **`--resume-reviewed`**: Phase 3 実行。Stage 01〜03 をスキップし、02_Summary.md の frontmatter `reviewed: true` が付いた動画だけを対象に Stage 04〜05 を走らせる。`--synthesis-only` とは異なり Stage 04 を含めて再実行する。探索は Phase 1 のプレイリストフォルダを「当日 (新しい順) → それ以前の日 (新しい順)」でたどるため、**校閲が翌日になっても `--run-timestamp` を渡し直す必要はない**。別日のフォルダを採用したときは `[resume] <video_id>: reviewed on YYYY-MM-DD` を表示する。判定はあくまで `reviewed: true` が先で、日付は同順位のときの並び順である — つまり**当日のフォルダがあっても、そこが未承認なら前日の承認済みが選ばれる** (同日に Phase 1 を流し直した直後がこれに当たる)。未来日付のフォルダは対象外。どの日のフォルダも、日付を除いたタイトルが完全一致するものだけを見る。
- **`--handson`**: 単一長編動画 (スライド提示の講演) からハンズオン教材を生成する専用モード。通常の 01〜05 を置き換え、転写 → LECTURE/QA/TIPS 区間分類 → ステップ計画 (Q&A/Tips 知見の無損失割当) → ステップ毎の窓クリップ → ステップノート + MOC + 巻末 Q&A/Tips まとめを `Permanent Note/09_YouTube学習_Session_only` 配下 (08 と同一ユニット構造) へ書く。既定 config は `config.handson.json` (`--config` で上書き可)。単一動画 URL 必須 (playlist は UsageError)。`--sub-agents`/`--video-range`/`--synthesis-only`/`--resume-reviewed`/`--stop-after-capture`/`--skip-synthesis`/`--local-media` とは排他。詳細は `docs/handson-mode.md`。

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

### 並列処理

- **`--concurrency N`** (1〜5, default 1): 動画単位を `asyncio.Semaphore(N)` で並列に回す。Whisper (tier 3 文字起こし) は内部のファイルロックで常に 1 本ずつ、他段は並列。
- **`--sub-agents N`** (1〜8, default 1): 01〜04 を N 個の別プロセスに分けて並列に実行し、Stage 05 は最後に 1 回だけ実行する。`--dry-run` と、`--synthesis-only` などの段を選ぶフラグとは併用できない。詳細は [`sub-agents.md`](sub-agents.md)。

### Stage 03 (Capture)

- **`--capture-format {auto,webp,gif}`** (default `auto`):
  - `auto`: ffmpeg に libwebp があれば `direct` WebP、なければ `gif2webp` 経由 WebP、両方無ければ native GIF にフォールバック。
  - `webp`: WebP を強制。エンコーダが無ければ `format_unavailable` で 03 は失敗。
  - `gif`: 2-pass palette の GIF を必ず出力。
  - どの形式でも、窓の中で絵の変化が 2 回以下の場面 (止まったスライド、字幕が出るだけ、スライドが 1 回替わるだけ) は、いちばん長く映っている絵の静止画 1 コマになる。3 回以上なら今までどおり動く画像。
- **`--capture-backend {host,docker}`** (default `host`): `docker` は yt-dlp / ffmpeg をコンテナの中で実行する。先にイメージを作る。`--local-media` とは併用できない。詳細は [`docker.md`](docker.md)。

### AI モデル

- **`--model`** (default `sonnet`): Stage 02 (要約) / 04 (学習材料) / 05 (synthesis) が使う `claude -p` モデル。`sonnet` / `haiku` / `opus` のエイリアス、または full ID (`claude-sonnet-4-6` 等)。

### Stage 05 (Synthesis) チューニング

- **`--min-playlist-size N`** (default 3, 1〜100): Stage 05 を起動する最低動画成功数。`--synthesis-only` でも適用。
- **`--max-chapters N`** (1〜30, default 未指定): β (ChapterArchitect) に章数上限をプロンプトで指示。未指定なら β が内容量に応じて自動決定 (3 章以上)。
- **`--synthesis-timeout N`** (60 以上の秒数, default auto): エージェント 1 回ごとのタイムアウト。auto は `300 + 60 × 動画数`。
- **`--synthesis-profile {auto,standard,parallel,full,parallel+full}`** (default `auto`): エージェントの構成。auto は 15 本以下で `standard`、16〜30 本で `parallel`、31 本以上で `parallel+full`。詳細は [`agent-teams-profiles.md`](agent-teams-profiles.md)。

### リトライ / 再実行

- **`--force-video VIDEO_ID`** (繰り返し可): checkpoint で完了扱いになっている video_id を無視して再処理。例: `--force-video abc123 --force-video xyz789`

### 設定

- **`--config PATH`**: デフォルトは repo root の `config.json`。別環境用 JSON を渡したいときに使う。

## よく使うパターン

```bash
# プレイリストを通常実行 (01〜05)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"

# 書き込みなし (AI は呼ぶ。Stage 03 から先は確かめられない)
uv run python -m pipeline_youtube.main "<URL>" --dry-run

# CI / 試運転用に軽く
uv run python -m pipeline_youtube.main "<URL>" --model haiku --capture-format gif --skip-synthesis

# 5 本同時処理
uv run python -m pipeline_youtube.main "<URL>" --concurrency 5

# 05 だけを新しいフォルダに作り直す (同じ日のうち・--sub-agents は付けない): 通常の実行をもう 1 度
uv run python -m pipeline_youtube.main "<URL>" --max-chapters 6

# 前の日の 04 から 05 だけ作り直す (前の回の 05 に上書きするので、上の注意を読む)
uv run python -m pipeline_youtube.main "<URL>" --synthesis-only --max-chapters 6

# 要約を自分で確かめてから続ける (2 回に分けて実行)
uv run python -m pipeline_youtube.main "<URL>" --stop-after-capture
#   Obsidian で 02_Summary_Processing_Unit のノートを読み、よければ frontmatter の reviewed を true に替える
uv run python -m pipeline_youtube.main "<URL>" --resume-reviewed

# 単一動画 (Stage 05 は 3 本未満なので自動スキップ)
uv run python -m pipeline_youtube.main "https://www.youtube.com/watch?v=VIDEO_ID"
```

## Exit コード

- `0`: 最後まで実行した。**一部の動画や Stage 05 が失敗しても `0`** なので、`=== Video processing summary ===` の `FAIL` と `[error] synthesis:` の行を見る
- `1`: プレイリストに動画が 1 本も無かった / フェッチ失敗 / `--handson` の失敗
- `2`: URL 未指定 (usage 表示)、またはオプションか設定の誤り
- `--sub-agents` が 2 以上の時: 全部のワーカーが失敗したか、Stage 05 のプロセスが異常終了した時は `1`、ほかは `0`
- その他: Python 例外 — traceback が stderr に出力される
