def test_calibration_kept_when_embedders_are_passed_in() -> None:
    from fakes import InMemoryGallery, RandomEmbedder  # noqa: PLC0415
    from recognar.core.config import EmbedderConfig, RecognarConfig, ScoreCalibration  # noqa: PLC0415
    from recognar.resolver.builder import build_resolver  # noqa: PLC0415

    cal = ScoreCalibration(accept=0.7, reject=0.3)
    cfg = RecognarConfig(embedders=[EmbedderConfig(kind="generic_hist", calibration=cal)])
    emb = RandomEmbedder()
    r = build_resolver(cfg, embedders=[emb], gallery=InMemoryGallery())
    assert r._calibration(emb.model_name) == cal
