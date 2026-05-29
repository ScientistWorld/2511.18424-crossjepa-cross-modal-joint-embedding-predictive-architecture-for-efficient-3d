# Checklist

- [x] Read paper markdown and identify core method
- [x] Fill briefing files
- [x] Fill `scoring/reference.json`
- [x] Implement scaled CrossJEPA method
- [x] Implement reusable evaluator that does not import from `method/`
- [x] Add environment setup and runnable scripts
- [x] Validate reference/scaffold with `python validate.py --reference-only`
- [x] Complete first compute job
- [x] Inspect reproduced scores and update milestone
- [x] Run longer scaled method with trivial-baseline comparison
- [x] Rerun smaller scaled method against input-independent random features
- [x] Reach scaled `core_claim`
- [x] Run ModelNet40 HDF5 expansion
- [x] Reach `core_claim_plus`
- [x] Try longer ModelNet40 training from cached targets
- [x] Package final reproducible script around the best verified ModelNet40 run
- [x] Add paper-matching DINOv2 ViT-B/14 teacher support
- [ ] Complete a DINOv2-target ModelNet40 job
