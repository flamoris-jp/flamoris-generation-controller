# Generation Controller 2.9.0

Registered control-map-only txt2img definitions now accept one optional catalog LoRA.
Existing definitions and schema 8 recipes need no migration. The model and both
text encoders use the adapter while ControlNet receives the original VAE.
No node policy or training changes are required.
