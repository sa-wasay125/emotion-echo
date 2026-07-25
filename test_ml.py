import sys 
from pathlib import Path 
sys.path.insert(0, str(Path.cwd() / 'ml')) 
from predict_fusion import predict_fusion_emotion, FusionEmotionPredictor 
print('import OK') 
