import io
p = "/home/local-user/cseanonymous/cs308/code/gaussian-grouping/render_lerf_mask.py"
src = io.open(p, encoding="utf-8").read()
old = """    image = (rendering0.permute(1,2,0) * 255).cpu().numpy().astype(\x27uint8\x27)
    text_mask, annotated_frame_with_mask = grouned_sam_output(groundingdino_model, sam_predictor, TEXT_PROMPT, image)"""
new = """    image = (rendering0.permute(1,2,0) * 255).cpu().numpy().astype(\x27uint8\x27)
    # [CS308 patch] free render buffers + fp16 autocast for the Grounded-SAM
    # object-id selection step so it fits 11GB GPUs. Only affects which object
    # ids are selected on view 0; evaluated masks still come from rendered
    # identity logits exactly as upstream.
    del results0, rendering0, rendering_obj0, logits
    torch.cuda.empty_cache()
    with torch.autocast(device_type=\x27cuda\x27, dtype=torch.float16):
        text_mask, annotated_frame_with_mask = grouned_sam_output(groundingdino_model, sam_predictor, TEXT_PROMPT, image)
    torch.cuda.empty_cache()"""
assert src.count(old) == 1, "pattern not found exactly once"
io.open(p, "w", encoding="utf-8").write(src.replace(old, new))
print("PATCH_APPLIED")
