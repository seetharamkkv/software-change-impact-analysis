# Data layout

```text
data/
  repos/           # full git clones of subject repositories (gitignored)
    requests/      # psf/requests — first real SCIB corpus
  fixtures/        # generated synthetic git repos (gitignored)
  scib/            # SCIB sample artifacts / audits
    v0.1/
      synthetic/
      audit/
```

Subject repos live under `data/repos/<short-name>/` and are referenced from `configs/repos/*.yaml`.
