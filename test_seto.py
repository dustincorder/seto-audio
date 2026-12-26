import torch

from seto import Encoder, Features, MixScorer, SPEC


@torch.no_grad()
def test_contract():
    waveform = torch.randn(2, SPEC["sample_rate"] * SPEC["window_seconds"])
    mel = Features()(waveform)
    assert mel.shape[:3] == (2, 1, SPEC["n_mels"])
    embedding, mood = Encoder().eval()(mel)
    assert embedding.shape == (2, SPEC["embedding_dim"])
    torch.testing.assert_close(embedding.norm(dim=1), torch.ones(2))
    assert mood.shape == (2, 10)
    assert ((0 <= mood) & (mood <= 1)).all()
    score, seconds, styles = MixScorer()(embedding, embedding.flip(0), torch.zeros(2, 5))
    assert score.shape == seconds.shape == (2, 1)
    assert ((0 <= score) & (score <= 1)).all()
    assert ((2 <= seconds) & (seconds <= 12)).all()
    assert styles.shape == (2, 4)
