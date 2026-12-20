"""User-facing texts of pricing notes, lot notes and the template explanation, in English and
Russian. Deterministic templates only: every number is computed by the caller and passed in.

`get(lang)` returns the text set for a language ("en" or "ru"). The English texts are the
original API wording (clients and tests match on them); the Russian ones are written for a
pallet trader.
"""

from __future__ import annotations

from typing import Literal

Lang = Literal["en", "ru"]
LANGS: tuple[str, ...] = ("en", "ru")
DEFAULT_LANG: Lang = "en"


def fmt_amount(amount: float) -> str:
    """12 345 (thin grouping with a space, no decimals)."""
    return f"{int(round(amount)):,}".replace(",", " ")


def size_label(size: str) -> str:
    """'1200x800' (mm) -> '120×80' (cm), as the interface shows it; other ids are kept."""
    parts = size.lower().split("x")
    if len(parts) == 2 and all(p.isdigit() and int(p) % 10 == 0 for p in parts):
        return f"{int(parts[0]) // 10}×{int(parts[1]) // 10}"
    return size


def ru_plural(n: int, one: str, few: str, many: str) -> str:
    """Russian noun form after a number: 1 паллета, 2 паллеты, 5 паллет, 21 паллета, 11 паллет."""
    n = abs(int(n))
    if 11 <= n % 100 <= 14:
        return many
    if n % 10 == 1:
        return one
    if 2 <= n % 10 <= 4:
        return few
    return many


def ru_pallets(n: int) -> str:
    return f"{n} {ru_plural(n, 'паллета', 'паллеты', 'паллет')}"


class En:
    lang: Lang = "en"

    VERDICT = {"good_deal": "good deal", "fair": "fair", "overpriced": "overpriced"}
    VERDICT_TEXT = {"good_deal": "good deal", "fair": "fair price", "overpriced": "overpriced",
                    "unknown": "not rated"}

    # ---- helpers
    def where_detected(self, n_photos: int) -> str:
        return "in the photo" if n_photos == 1 else f"in the {n_photos} included photos"

    def pct(self, value: float) -> str:
        return f"{value:+.1f}%"

    def photo_label(self, index: int, filename: str | None) -> str:
        return f"photo {index + 1}" + (f" ({filename})" if filename else "")

    # ---- pricing notes (pricing.price_lot)
    def unsorted_note(self, price: int, currency: str, size: str | None, unsorted: int, detected: int) -> str:
        applied = f" (applied to {unsorted} of {detected} pallets)." if unsorted != detected else "."
        if size is None:
            return ("The model only counts pallets; it does not recognise type or grade. The price assumes "
                    f"the flat price for unsorted pallets, {fmt_amount(price)} {currency} per pallet" + applied)
        return ("The model only counts pallets; it does not recognise type, grade or size. The price assumes "
                f"{size_label(size)} pallets at {fmt_amount(price)} {currency} per pallet" + applied)

    def no_photos(self) -> str:
        return "No photos are included; cannot suggest a price."

    def no_pallets(self, n_photos: int) -> str:
        return f"No pallets were detected {self.where_detected(n_photos)}; cannot suggest a price."

    def implausible_quantity(self, claimed: int) -> str:
        return f"Ignored implausible claimed quantity ({claimed})."

    def _photos_word(self, n_photos: int) -> str:
        return "photo" if n_photos == 1 else "photos"

    def quantity_mismatch(self, claimed: int, detected: int, n_photos: int) -> str:
        return (f"Listing claims {claimed} pallets but {detected} were detected {self.where_detected(n_photos)} "
                f"(the {self._photos_word(n_photos)} may not show the whole lot).")

    def extrapolated(self, claimed: int, all_unsorted: bool, total: float, avg: float, currency: str) -> str:
        basis = "flat unsorted price" if all_unsorted else "detected class mix"
        return (f"Extrapolated price for the claimed {claimed} pallets using the {basis}: "
                f"{fmt_amount(total)} {currency} (avg {fmt_amount(avg)} {currency}/pallet).")

    def seller_placeholder(self, raw: float) -> str:
        return f"Seller price {raw} looks like a placeholder; it was not compared."

    def seller_too_large(self) -> str:
        return "Seller price is implausibly large; it was not compared."

    def seller_converted(self, raw: float, listing_cur: str, rate: float, currency: str, seller: float) -> str:
        return (f"Seller price {fmt_amount(raw)} {listing_cur} converted at "
                f"{rate:g} {currency}/{listing_cur} = {fmt_amount(seller)} {currency}.")

    def seller_other_currency(self, listing_cur: str, currency: str) -> str:
        return f"Seller price is in {listing_cur}, price table is in {currency}; not compared."

    def no_seller_price(self) -> str:
        return "No seller price found in the listing."

    def suggested_zero(self) -> str:
        return "Suggested price is 0 (all detected classes are priced at 0); not compared."

    def per_pallet(self, per: float, seller: float, claimed: int, avg: float, currency: str,
                   all_unsorted: bool, pct: float, would: str, n_photos: int) -> str:
        what = "unsorted pallets" if all_unsorted else "detected mix"
        verb = "is" if n_photos == 1 else "are"
        return (f"Per pallet the seller asks {fmt_amount(per)} {currency} ({fmt_amount(seller)} / {claimed}) vs "
                f"{fmt_amount(avg)} {currency} for the {what}: {pct:+.1f}% "
                f"(would be '{self.VERDICT[would]}' if the {self._photos_word(n_photos)} {verb} representative).")

    def no_verdict_mismatch(self, n_photos: int) -> str:
        return ("No verdict: the seller's lot price covers a different number of pallets "
                f"than the {self._photos_word(n_photos)}.")

    def implausible_ratio(self, ratio: float) -> str:
        return (f"Seller price differs from the suggested price by more than {ratio:g}x; "
                "it is probably a typo or a placeholder, so no verdict is given.")

    # ---- lot notes (lot.lot_notes)
    def duplicate(self, label: str, orig_label: str) -> str:
        return (f"{label[:1].upper() + label[1:]} looks like a copy of {orig_label} (same picture, "
                "possibly re-encoded or resized); it is excluded from the totals.")

    def excluded(self, names: str) -> str:
        return f"Excluded from the totals: {names}."

    def summed(self, n: int) -> str:
        return (f"Counts are summed over {n} photos, assuming each photo shows different pallets. "
                "If two photos show the same pallets (for example the same stack from another angle), "
                "turn one of them off.")

    # ---- LLM notes (agent)
    def llm_skipped(self, name: str, skipped: str) -> str:
        return f"LLM ({name}) {skipped}. The listing was read by the offline extractor."

    def llm_unavailable(self, name: str, reason: str) -> str:
        return f"LLM ({name}) unavailable: {reason}. The listing was read by the offline extractor."

    # ---- template explanation (agent.template_explanation)
    def expl_no_photos(self) -> str:
        return "No photos are included, so no purchase price can be suggested."

    def expl_no_pallets(self, n_photos: int) -> str:
        return f"No pallets were detected {self.where_detected(n_photos)}, so no purchase price can be suggested."

    def expl_class(self, ptype: str, grade: str, count: int) -> str:
        if ptype == "unknown":
            return f"{count} unsorted"
        return f"{count} {ptype} {grade.replace('_', ' ')}"

    def expl_detected(self, total: int, n_photos: int, parts: str | None) -> str:
        in_photos = f" in {n_photos} photos" if n_photos > 1 else ""
        parts = parts if parts is not None else "count only: type and grade not recognised"
        return f"Detected {total} pallets{in_photos} ({parts})."

    def expl_suggested(self, price: int, avg: float | None, currency: str, size: str | None) -> str:
        per = f" (about {fmt_amount(avg)} {currency} per pallet" if avg is not None else ""
        if size is not None and avg is not None:
            per += f", {size_label(size)} pallets"
        return f"Suggested purchase price: {fmt_amount(price)} {currency}" + (per + ")." if per else ".")

    def expl_seller(self, seller: int, currency: str, diff_pct: float, verdict: str) -> str:
        return (f"The seller asks {fmt_amount(seller)} {currency} "
                f"({diff_pct:+.1f}% vs suggested): {self.VERDICT_TEXT[verdict]}.")

    def expl_no_seller(self) -> str:
        return "No seller price was found in the listing."

    def expl_mismatch(self, claimed: int, n_photos: int) -> str:
        what = self._photos_word(n_photos)
        return (f"The listing claims {claimed} pallets, which differs from the {what}; "
                f"the {what} may not show the whole lot.")


class Ru(En):
    lang: Lang = "ru"

    VERDICT = {"good_deal": "выгодно", "fair": "рыночная цена", "overpriced": "цена завышена"}
    VERDICT_TEXT = {"good_deal": "выгодно", "fair": "рыночная цена", "overpriced": "цена завышена",
                    "unknown": "без оценки"}
    TYPES = {"euro": "евро", "standard": "стандарт"}
    GRADES = {"grade_1": "1-й сорт", "grade_2": "2-й сорт", "needs_repair": "требуют ремонта"}

    def where_detected(self, n_photos: int) -> str:
        return "на фото" if n_photos == 1 else f"на выбранных фото ({n_photos})"

    def pct(self, value: float) -> str:
        return f"{value:+.1f}%".replace(".", ",")

    def photo_label(self, index: int, filename: str | None) -> str:
        return f"фото {index + 1}" + (f" ({filename})" if filename else "")

    def unsorted_note(self, price: int, currency: str, size: str | None, unsorted: int, detected: int) -> str:
        applied = f" Ставка применена к части паллет: {unsorted} из {detected}." if unsorted != detected else ""
        if size is None:
            return ("Модель только считает паллеты и не определяет тип и сорт. Цена рассчитана по единой ставке "
                    f"для несортированных паллет: {fmt_amount(price)} {currency} за паллету." + applied)
        return ("Модель только считает паллеты и не определяет тип, сорт и размер. Цена рассчитана для паллет "
                f"{size_label(size)}: {fmt_amount(price)} {currency} за паллету." + applied)

    def no_photos(self) -> str:
        return "Не выбрано ни одного фото, поэтому цену предложить нельзя."

    def no_pallets(self, n_photos: int) -> str:
        return f"Паллеты {self.where_detected(n_photos)} не найдены, поэтому цену предложить нельзя."

    def implausible_quantity(self, claimed: int) -> str:
        return f"Заявленное количество ({claimed}) неправдоподобно, оно не учитывается."

    def quantity_mismatch(self, claimed: int, detected: int, n_photos: int) -> str:
        return (f"В объявлении — {ru_pallets(claimed)}, {self.where_detected(n_photos)} — {ru_pallets(detected)} "
                "(возможно, на фото видна не вся партия).")

    def extrapolated(self, claimed: int, all_unsorted: bool, total: float, avg: float, currency: str) -> str:
        basis = "по единой ставке" if all_unsorted else "по составу найденных паллет"
        return (f"Если в партии действительно {ru_pallets(claimed)}, её цена {basis} — "
                f"{fmt_amount(total)} {currency} (в среднем {fmt_amount(avg)} {currency} за паллету).")

    def seller_placeholder(self, raw: float) -> str:
        return f"Цена продавца {raw} похожа на заглушку, поэтому она не сравнивается."

    def seller_too_large(self) -> str:
        return "Цена продавца неправдоподобно велика, поэтому она не сравнивается."

    def seller_converted(self, raw: float, listing_cur: str, rate: float, currency: str, seller: float) -> str:
        return (f"Цена продавца {fmt_amount(raw)} {listing_cur} пересчитана по курсу "
                f"{rate:g} {currency}/{listing_cur}: {fmt_amount(seller)} {currency}.")

    def seller_other_currency(self, listing_cur: str, currency: str) -> str:
        return f"Цена продавца указана в {listing_cur}, а цены в прайсе — в {currency}; сравнение не проводится."

    def no_seller_price(self) -> str:
        return "Цена продавца в объявлении не найдена."

    def suggested_zero(self) -> str:
        return "Рекомендуемая цена равна 0 (все найденные категории стоят 0), сравнение не проводится."

    def per_pallet(self, per: float, seller: float, claimed: int, avg: float, currency: str,
                   all_unsorted: bool, pct: float, would: str, n_photos: int) -> str:
        what = "несортированные паллеты" if all_unsorted else "найденный состав"
        photos = "фото показывает" if n_photos == 1 else "фото показывают"
        return (f"За паллету продавец просит {fmt_amount(per)} {currency} ({fmt_amount(seller)} / {claimed}), "
                f"наша цена за {what} — {fmt_amount(avg)} {currency}: {self.pct(pct)} "
                f"(оценка была бы «{self.VERDICT[would]}», если {photos} типичные паллеты партии).")

    def no_verdict_mismatch(self, n_photos: int) -> str:
        return ("Оценки нет: цена продавца относится ко всей партии, а количество паллет в ней "
                "другое, чем на фото.")

    def implausible_ratio(self, ratio: float) -> str:
        return (f"Цена продавца отличается от рекомендуемой больше чем в {ratio:g} раз; "
                "скорее всего, это опечатка или заглушка, поэтому оценки нет.")

    def duplicate(self, label: str, orig_label: str) -> str:
        return (f"{label[:1].upper() + label[1:]} похоже на копию {orig_label} (тот же снимок, возможно "
                "пересохранённый или уменьшенный), поэтому не учитывается в итоге.")

    def excluded(self, names: str) -> str:
        return f"Не учитываются в итоге: {names}."

    def summed(self, n: int) -> str:
        return (f"Количество сложено по {n} фото: считаем, что на каждом фото разные паллеты. "
                "Если на двух фото одни и те же паллеты (например, одна стопка с разных ракурсов), "
                "отключите одно из них.")

    def llm_skipped(self, name: str, skipped: str) -> str:
        return f"LLM ({name}) не вызывалась ({skipped}). Объявление разобрано без LLM."

    def llm_unavailable(self, name: str, reason: str) -> str:
        return f"LLM ({name}) недоступна ({reason}). Объявление разобрано без LLM."

    def expl_no_photos(self) -> str:
        return "Не выбрано ни одного фото, поэтому цену покупки предложить нельзя."

    def expl_no_pallets(self, n_photos: int) -> str:
        return f"Паллеты {self.where_detected(n_photos)} не найдены, поэтому цену покупки предложить нельзя."

    def expl_class(self, ptype: str, grade: str, count: int) -> str:
        if ptype == "unknown":
            return f"без сортировки — {count}"
        return f"{self.TYPES.get(ptype, ptype)}, {self.GRADES.get(grade, grade)} — {count}"

    def expl_detected(self, total: int, n_photos: int, parts: str | None) -> str:
        where = "На фото" if n_photos <= 1 else f"На {n_photos} фото"
        parts = parts if parts is not None else "модель только считает паллеты, тип и сорт не определяет"
        return f"{where} {ru_pallets(total)} ({parts})."

    def expl_suggested(self, price: int, avg: float | None, currency: str, size: str | None) -> str:
        text = f"Рекомендуемая цена покупки: {fmt_amount(price)} {currency}"
        if avg is None:
            return text + "."
        size_part = f" {size_label(size)}" if size is not None else ""
        return text + f" (около {fmt_amount(avg)} {currency} за паллету{size_part})."

    def expl_seller(self, seller: int, currency: str, diff_pct: float, verdict: str) -> str:
        return (f"Продавец просит {fmt_amount(seller)} {currency} "
                f"({self.pct(diff_pct)} к рекомендуемой цене): {self.VERDICT_TEXT[verdict]}.")

    def expl_no_seller(self) -> str:
        return "Цена продавца в объявлении не найдена."

    def expl_mismatch(self, claimed: int, n_photos: int) -> str:
        return (f"В объявлении заявлено: {ru_pallets(claimed)}, это не совпадает с фото; "
                "возможно, на фото видна не вся партия.")


_TEXTS: dict[str, En] = {"en": En(), "ru": Ru()}


def get(lang: str | None) -> En:
    """Text set for `lang` ("en" or "ru"); None means the default (English)."""
    return _TEXTS[lang or DEFAULT_LANG]
