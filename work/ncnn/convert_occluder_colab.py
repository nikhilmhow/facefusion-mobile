# Google Colab / Linux par chalane ke liye script:
# Isse FaceFusion ka xseg_1.onnx (occluder) download hokar NCNN format mein convert ho jayega.
# Run:
#   pip install onnx onnxsim pnnx
#   python convert_occluder_colab.py

import urllib.request
import subprocess
import os

url = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/xseg_1.onnx"
onnx_path = "xseg_1.onnx"

if not os.path.exists(onnx_path):
    print("Downloading xseg_1.onnx...")
    urllib.request.urlretrieve(url, onnx_path)

print("Converting xseg_1.onnx to NCNN via pnnx...")
subprocess.run(["pnnx", onnx_path, "inputshape=[1,3,256,256]"], check=True)

print("\nDone! Ab in dono files ko phone ke folder mein copy karein:")
print("  -> xseg_1.ncnn.param")
print("  -> xseg_1.ncnn.bin")
print("Phone path: Android/data/com.facefusion.mobile.debug/files/models/")
