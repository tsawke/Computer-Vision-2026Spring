import io
p = "/home/local-user/cseanonymous/cs308/code/gaussian-grouping/render_lerf_mask.py"
src = io.open(p, encoding="utf-8").read()

old1 = """    with torch.autocast(device_type=\x27cuda\x27, dtype=torch.float16):
        text_mask, annotated_frame_with_mask = grouned_sam_output(groundingdino_model, sam_predictor, TEXT_PROMPT, image)
    torch.cuda.empty_cache()"""
new1 = """    text_mask, annotated_frame_with_mask = grouned_sam_output(groundingdino_model, sam_predictor, TEXT_PROMPT, image, device=\x27cpu\x27)"""
assert src.count(old1) == 1, "old1 not found"
src = src.replace(old1, new1)

old2 = "    selected_obj_ids = select_obj_ioa(pred_obj, text_mask)"
new2 = "    selected_obj_ids = select_obj_ioa(pred_obj, text_mask.to(pred_obj.device))"
assert src.count(old2) == 1, "old2 not found"
src = src.replace(old2, new2)

old3 = "        sam.to(device=\x27cuda\x27)"
new3 = "        sam.to(device=\x27cpu\x27)  # [CS308 patch] SAM selection on CPU (11GB GPUs)"
assert src.count(old3) == 1, "old3 not found"
src = src.replace(old3, new3)

io.open(p, "w", encoding="utf-8").write(src)
print("PATCH2_APPLIED")
