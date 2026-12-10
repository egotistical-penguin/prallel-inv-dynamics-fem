---
name: python-docstrings-ja
description: このリポジトリの Python コードを追加・変更するときに、docstring と利用者向けの説明を日本語の Google スタイルで記述する。
---

# 日本語の Python docstring

- モジュール、公開クラス、公開関数・メソッドの説明を日本語で書く。docstring の1行目は、その対象の役割を表す短い要約にする。モジュールの docstring は import より前に置く。
- 引数や戻り値などの補足が必要なときは `Args:`、`Returns:`、`Raises:`、`Attributes:`、`Examples:`、`Note:` を使う。Google スタイルの見出しとコード識別子はそのまま使い、本文を日本語にする。`self` や型注釈だけで分かる型を繰り返さない。
- このライブラリの数値 API では、結果の解釈に必要な配列形状、単位、座標系、関節・節点・レンチの並びを記す。入力モデルから読む値と、別途与える物性・境界条件の区別も説明する。
- 例や README の説明も日本語で書く。公開 API の docstring と実際の実装を照合する。

[参考記事「GoogleスタイルのPython Docstringの入門」](https://qiita.com/11ohina017/items/118b3b42b612e527dc1d)
