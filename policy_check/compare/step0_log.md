# step0: 2026衆の公約ページと選挙前の版の照合(2026-12-26)

注意: このログには党ごとの件数がある。判定を盲検で行う人は読まない。

## 対象
- main_documents() の主文書は、みらい・れいわとも `2026衆_<党>_詳細.txt`(元はHTML。指定のURLのページそのもの)
- 保存済みの版は 2026-11-24 に党のサイトから取得したもの。同じ処理で .txt を作り直すと保存済みと一致した

## 取得(curl、1回目で成功、CDXは使わず)
| 時刻(JST) | URL | HTTP | 受信バイト(gzip) |
|---|---|---|---|
| 13:18:41 | https://web.archive.org/web/20260205090622id_/https://policy.team-mir.ai/policies | 200 | 516417 |
| 13:19:27 | https://web.archive.org/web/20260208090530id_/https://reiwa-shinsengumi.com/policy/ | 200 | 191238 |

## 数字を含む文の集合の比較(claims.py の drop_furniture、sentences(wrapped=False)、has_number、日本語を含むもの、重複は除く)
| 文書 | 今の版 | 選挙前の版 | 今の版だけ | 選挙前の版だけ |
|---|---|---|---|---|
| みらい | 267 | 275 | 13 | 21 |
| れいわ | 75 | 143 | 50 | 118 |

## 差し替え
- 2文書とも差し替えた。元の .html と .txt は manifestos/replaced/ に退避
- 差し替え前の output/claims.csv, claims_blind.csv は manifestos/replaced/output/ に複写(claims.csv は党名つき)
- manifestos/fetch_log.jsonl に2行追記
- python3 claims.py を再実行。全体の件数 1804 → 1880(idは振り直し)
- python3 -m pytest -q tests/test_claims.py: 67 passed
