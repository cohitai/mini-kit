from types import SimpleNamespace

from app.agent.shorten import check, shorten, words

LONG = (
    "I'm sorry to hear that. Your order from 2 March 2018 was delivered on 20 March 2018, "
    "8 days later than promised. Under our late-delivery policy you can keep the item and ask "
    "for a voucher, or return it for a full refund within 7 days of delivery [kb:late-delivery]. "
    "If you would like, I can ask a colleague to look into it with the carrier. Is there "
    "anything else I can help you with today?"
)


class Fake:
    def __init__(self, reply):
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.kw = kw
        msg = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_short_answers_are_left_alone():
    fake = Fake("never called")
    assert shorten("Delivered on 20 March [kb:x].", 40, client=fake, model="m") == (
        "Delivered on 20 March [kb:x]."
    )
    assert not hasattr(fake, "kw")


def test_a_good_rewrite_replaces_the_answer():
    short = (
        "Your order arrived on 20 March 2018, 8 days late. You can ask for a voucher or "
        "return it for a full refund within 7 days [kb:late-delivery]."
    )
    assert shorten(LONG, 40, client=Fake(short), model="m") == short
    assert words(short) <= 40


def test_rewrites_that_break_the_rules_are_refused():
    assert check(LONG, "Arrived 8 days late; voucher or refund.", 40) == "dropped a citation"
    assert check(LONG, "Arrived 9 days late [kb:late-delivery].", 40) == "added a number"
    assert check(LONG, "", 40) == "empty"
    bad = "Arrived 8 days late, refund within 30 days [kb:late-delivery]."
    assert shorten(LONG, 40, client=Fake(bad), model="m") == LONG


def test_off_and_errors_keep_the_full_answer():
    assert shorten(LONG, 0, client=Fake("x"), model="m") == LONG

    class Broken(Fake):
        def create(self, **kw):
            raise RuntimeError("llm down")

    assert shorten(LONG, 40, client=Broken(""), model="m") == LONG


def test_english_answer_in_a_portuguese_chat_is_translated():
    from app.agent.shorten import looks_english, to_language

    en = "Your order was delivered on 15 October 2018 [kb:delivery-times]."
    pt = "A sua encomenda foi entregue a 15 de outubro de 2018 [kb:delivery-times]."
    assert looks_english(en) and not looks_english(pt)
    assert to_language(en, "pt", client=Fake(pt), model="m") == pt
    assert to_language(pt, "pt", client=Fake("never"), model="m") == pt  # already Portuguese
    assert to_language(en, "en", client=Fake(pt), model="m") == en  # English chat
    lost = "A sua encomenda foi entregue a 15 de outubro de 2018."  # citation dropped
    assert to_language(en, "pt", client=Fake(lost), model="m") == en


def test_check_keeps_the_photo_and_the_order_status():
    from app.agent.shorten import check

    full = "Your photo shows no damage. Your order is still on its way [kb:returns]."
    assert (
        check(full, "No damage found. Still on its way [kb:returns].", 40)
        == "dropped what the photo shows"
    )
    assert (
        check(full, "Your photo shows no damage [kb:returns].", 40) == "dropped the order's status"
    )
    assert (
        check(full, "Your photo shows no damage; it's still on its way [kb:returns].", 40) is None
    )


def test_sentences_already_said_are_dropped():
    from app.agent.shorten import drop_repeats

    before = [
        {"role": "user", "content": "How late was it?"},
        {
            "role": "assistant",
            "content": "Your order was delivered on 20 June 2018, 47 days late [kb:late-delivery]. "
            "The 7-day return window has passed [kb:returns-window].",
        },
    ]
    again = (
        "Your order was delivered on 20 June 2018, 47 days late [kb:late-delivery]. "
        "I'm passing your case to a colleague, who will reply by email [kb:contact]."
    )
    assert drop_repeats(again, before) == (
        "I'm passing your case to a colleague, who will reply by email [kb:contact]. "
        "The details are in my earlier answer above."
    )
    # nothing new: the answer stays as it is
    only = "Your order was delivered on 20 June 2018, 47 days late [kb:late-delivery]."
    assert drop_repeats(only, before) == only
    # dropping would lose every citation: kept
    cited = only + " Is there anything else?"
    assert drop_repeats(cited, before) == cited
    assert drop_repeats(again, []) == again


def test_answers_close_with_an_offer_of_more_help():
    from app.agent.shorten import close_with_offer

    a = "It was delivered on 20 March, 8 days late [kb:late-delivery]."
    assert close_with_offer(a) == a + " Is there anything else I can help you with?"
    assert close_with_offer(a, "pt").endswith("Posso ajudar com mais alguma coisa?")
    assert close_with_offer(a, escalated=True) == a  # a hand-off ends with the hand-off
    asks = "Which order do you mean?"
    assert close_with_offer(asks) == asks
    offered = a + " Is there anything else I can help with?"
    assert close_with_offer(offered) == offered


def test_paraphrased_and_in_answer_repeats_are_dropped():
    from app.agent.shorten import drop_repeats

    before = [
        {
            "role": "assistant",
            "content": "Your order was delivered on 20 June 2018, 47 days late [kb:late-delivery].",
        }
    ]
    para = (
        "As I said, your order was delivered on 20 June 2018, which was 47 days late "
        "[kb:late-delivery]. "
        "A colleague will now look into it for you [kb:contact]."
    )
    from app.agent.shorten import drop_repeats_ref

    assert drop_repeats_ref(para, before, "pt") == (
        "A colleague will now look into it for you [kb:contact]. "
        "Os detalhes estão na minha resposta anterior, acima.",
        1,
    )
    twice = (
        "The return window of 7 days has already passed [kb:returns-window]. "
        "You can ask for a voucher instead. "
        "The 7 day return window has already passed for this order [kb:returns-window]."
    )
    assert drop_repeats(twice, []) == (
        "The return window of 7 days has already passed [kb:returns-window]. "
        "You can ask for a voucher instead."
    )


def test_a_refused_rewrite_gets_one_more_try_told_why():
    from app.agent.shorten import REFUSED

    class Seq(Fake):
        def __init__(self, replies):
            super().__init__(None)
            self.replies, self.prompts = list(replies), []

        def create(self, **kw):
            self.prompts.append(kw["messages"][0]["content"])
            self.reply = self.replies.pop(0)
            return super().create(**kw)

    good = "Delivered 20 March 2018, 8 days late; voucher or refund in 7 days [kb:late-delivery]."
    fake = Seq(["Delivered 20 March 2018, 8 days late.", good])  # first one drops the citation
    before = REFUSED["dropped a citation"]
    assert shorten(LONG, 40, client=fake, model="m") == good
    assert "dropped a citation" in fake.prompts[1] and "[kb:late-delivery]" in fake.prompts[1]
    assert REFUSED["dropped a citation"] == before + 1
    # two bad tries: the full answer stays
    assert shorten(LONG, 40, client=Seq(["nope"] * 2), model="m") == LONG


def test_a_whole_repeat_becomes_one_line():
    from app.agent.shorten import drop_repeats_ref, said_again

    handoff = (
        "I have escalated your request to a human agent who will assist you with the refund. "
        "A team member will be with you shortly to guide you through the steps."
    )
    before = [{"role": "assistant", "content": handoff}]
    assert drop_repeats_ref(handoff, before) == ("", 1)
    assert said_again("en", handed_over=True).startswith("You're welcome!")
    assert said_again("de") == "Das habe ich oben schon beantwortet."
