from groundtruth.corpus import chunk_corpus, chunk_document, header, sentence_spans


def test_sentence_split_respects_legal_abbreviations(tiny_doc):
    sents = [tiny_doc.text[s:e] for s, e in sentence_spans(tiny_doc.text)]
    assert sents[0] == "Wex. Rev. Stat. § 12-415 governs fault."
    assert sents[1] == "The court in No. A-11-0562 agreed."
    assert len(sents) == 5


def test_spans_round_trip_to_source(tiny_doc):
    for c in chunk_document(tiny_doc, size=10, overlap=1):
        assert tiny_doc.text[c.start:c.end] == c.text


def test_chunks_respect_size_and_overlap(docs):
    doc = docs["op-pellham-2009"]
    chunks = chunk_document(doc, size=60, overlap=1)
    assert all(c.n_words <= 60 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start > a.start  # always makes progress
        if len(a.text.split(". ")) > 1:  # a multi-sentence chunk carries its last sentence over
            assert b.start < a.end
    assert chunks[-1].end == len(doc.text.rstrip())


def test_no_overlap_partitions_document(docs):
    doc = docs["op-ravel-2012"]
    chunks = chunk_document(doc, size=80, overlap=0)
    assert all(b.start >= a.end for a, b in zip(chunks, chunks[1:]))


def test_long_sentence_is_split_on_words(tiny_doc):
    chunks = chunk_document(tiny_doc, size=8, overlap=0)
    assert all(c.n_words <= 8 for c in chunks)


def test_contextual_headers_keep_spans(tiny_doc):
    plain = chunk_corpus({"tiny": tiny_doc}, 10, 0)
    headed = chunk_corpus({"tiny": tiny_doc}, 10, 0, contextual_headers=True)
    h = header(tiny_doc)
    assert "No. A-1" in h and "Tiny v. Test" in h
    for p, q in zip(plain, headed):
        assert (p.start, p.end) == (q.start, q.end) and q.text == h + p.text
