
import os


'''
# 遮挡
for ModelName in ['src','tgt']:
    for NIdx in range(6):
        for ExpertIdx in range(8):
            os.system(f".\\venv\\Scripts\\python.exe .\\SwitchTransformer\\main.py experiment  --num 100000 --GpuNum 1 --batch_size 16 --Occlusion_ModelName {ModelName} --Occlusion_NIdx {NIdx} --Occlusion_ExpertIdx {ExpertIdx}")  
'''



for NumIdx in range(10):
    num = (NumIdx+1)*10000
    os.system(f".\\venv\\Scripts\\python.exe .\\SwitchTransformer-1\\main.py experiment  --num {num} --GpuNum 1 --batch_size 4")