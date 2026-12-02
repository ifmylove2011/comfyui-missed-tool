from .trim_bg import TrimBG, TrimBGAdvanced
from .img_queue_load import ImageQueueLoader
from .img_load import LoadImageA
from .text_file_save import TxtSave, TextSplitToList, TextRegexSelector
from .image_process import ScaleMultilplePixels, ImageSharpnessCheck
from .lora_merge import LoraLoader, LoraSaver, LoraMerger
from .girlslike_lora import GirlsLikeLoraLoader
from .image_fill_rm import ColorImageFillRm
from .face_tilt_check import FaceTiltAndAreaNode, FacePastePositionCalculator
from .face_similarity_check import AdaFaceIdentitySimilarity, AdaFaceSimilarityTopK, FaceRecSimilarityTopK, InsightFaceSimilarityTopK, HybridFaceSimilarityTopK, FaceIdentitySimilarity
from .xy_plot import NODE_CLASS_MAPPINGS as XY_NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS as XY_NODE_DISPLAY_NAME_MAPPINGS

NODE_CLASS_MAPPINGS = {
    "GirlsLikeLoraLoader": GirlsLikeLoraLoader,
    "TrimBG": TrimBG,
    "TrimBGAdvanced": TrimBGAdvanced,
    "ColorImageFillRm": ColorImageFillRm,
    "ImageQueueLoader": ImageQueueLoader,
    "LoadImageA": LoadImageA,
    "TxtSave": TxtSave,
    "TextSplitToList": TextSplitToList,
    "TextRegexSelector": TextRegexSelector,
    "ScaleMultilplePixels": ScaleMultilplePixels,
    "ImageSharpnessCheck": ImageSharpnessCheck,
    "FaceTiltCheck": FaceTiltAndAreaNode,
    "FacePastePositionCalculator": FacePastePositionCalculator,
    "FaceSimilarityTopK": FaceRecSimilarityTopK,
    "InsightFaceSimilarityTopK": InsightFaceSimilarityTopK,
    "AdaFaceSimilarityTopK": AdaFaceSimilarityTopK,
    "HybridFaceSimilarityTopK": HybridFaceSimilarityTopK,
    "FaceIdentitySimilarity": FaceIdentitySimilarity,
    "AdaFaceIdentitySimilarity": AdaFaceIdentitySimilarity,
    "LoraLoad": LoraLoader,
    "LoraMerge": LoraMerger,
    "LoraSaver": LoraSaver,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GirlsLikeLoraLoader": "GirlsLike LoRA 按人名加载",
    "TrimBG": "TrimBG",
    "TrimBGAdvanced": "TrimBG Advanced",
    "ColorImageFillRm": "Color Image Fill Rm",
    "ImageQueueLoader": "Image Queue Loader",
    "LoadImageA": "Load Image Alpha",
    "TxtSave": "Save Txt File",
    "TextSplitToList": "Text Split",
    "TextRegexSelector": "Text Regex Selector",
    "ScaleMultilplePixels": "Scale Image to Multilple Pixels",
    "ImageSharpnessCheck": "Image Sharpness Check",
    "FaceTiltCheck": "Face Tilt Check",
    "FacePastePositionCalculator": "Face Paste Position",
    "FaceSimilarityTopK": "Face Similarity TopK (dlib)",
    "InsightFaceSimilarityTopK": "Face Similarity TopK (ArcFace)",
    "AdaFaceSimilarityTopK": "Face Similarity TopK (AdaFace)",
    "HybridFaceSimilarityTopK": "Face Similarity TopK (dlib + ArcFace)",
    "FaceIdentitySimilarity": "Face Identity Centroid (ArcFace)",
    "AdaFaceIdentitySimilarity": "Face Identity Centroid (AdaFace)",
    "LoraLoad": "Lora Load",
    "LoraMerge": "Lora Merge",
    "LoraSaver": "Lora Save",
}

NODE_CLASS_MAPPINGS.update(XY_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(XY_NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./web"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
