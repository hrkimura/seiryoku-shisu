# 党勢指数v4.1の運用手順(あなたがやること)

v4.1は、英語版Wikipediaの支持率の表に新しい調査が載ったときだけ計算し直します。それまで誤差の範囲だった党が誤差を超えて動いたときに、記事の下書き(PDF付き)を自動で作り、デスクトップに通知します。同じ党が同じ向きに動き続けている間は、通知しません。

## 最初に1回だけ

1. 紹介記事を確認する: `notes/v41_draft.pdf`
2. noteに公開する
   - 本文: `notes/v41_draft_for_note.md` を貼る
   - 図: `notes/images/v41_all.png`、`v41_history.png` を、本文の画像の位置にアップロードする
3. 公開した紹介記事のURLを、次のファイルに1行で書く(以後の知らせる記事に、このURLが入る)
   ```
   ! echo "https://note.com/good_nerine4177/n/xxxxxxxx" > /home/kimura/Desktop/program/色々/20260831_政党影響力指数/notes/v41_intro_url.txt
   ```
4. タイマーを有効にする(毎日12時30分に確認。ネットワークが切れている日は失敗の通知が出るが、翌日以降に取り直すので放っておいてよい)
   ```
   ! systemctl --user enable --now seiryoku-shisu-v41.timer
   ```
5. コミットする(Claudeに頼めばコマンドを出す)

## 通知が来たとき

通知には、動いた党と、下書きのPDFの場所が出ます。下書きは `notes/v41_updates/<調査の日付>/` にあります。

1. PDF(`v41_update_draft.pdf`)を読む
2. 解説を足したい、文面を直したいときは、Claudeに「v41_updates/<日付> の記事を直して」と頼む(Claudeが下書きを直し、note用ファイルとPDFを作り直す)
3. noteに公開する
   - 本文: `v41_update_draft_for_note.md` を貼る
   - 図: 同じフォルダの `images/` の2枚
4. コミットする(Claudeに頼めばコマンドを出す)

公開しないと決めた動きは、何もしなくてよい。次の通知は、別の党が動いたときか、その党の動きがいったん誤差の範囲に戻ってから再び超えたときに出ます。

## 失敗の通知が来たとき

「seiryoku-shisu-v41.service が失敗しました」と出たら、Claudeに「v41のサービスが失敗した」と伝える。ネットワークの切断なら翌日に自動で回復します。

## 国政選挙のあと

- 総選挙の後は、英語版Wikipediaの「next」のページの行が、その選挙の名前のページへ移ります。取り込むページの一覧を直す必要があるので、総選挙が終わったらClaudeに「v4.1の支持率のページを更新して」と頼む
- v3のパラメータが推定し直されると、v4.1の世論調査の部分も自動で推定し直します(1分ほど)

## やめるとき

```
! systemctl --user disable --now seiryoku-shisu-v41.timer
```

## 手で動かすとき

ネットワークにつながっている状態で:
```
! cd /home/kimura/Desktop/program/色々/20260831_政党影響力指数 && PYTHONPATH=src python3 -m seiryoku.poll_v41 watch
```
新しい調査がなければ「新しい調査はない」と出て終わります。
