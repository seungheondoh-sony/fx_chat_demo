import os
import ast
import json
from llm4mp.common_utils.fx_utils import load_fx_config
import librosa
import numpy as np
import soundfile as sf
fx_config = load_fx_config("ndsp")

dry_path = "/data/share/medleydb/preprocessed/silence_trimmed/fx_normalized/RAW_instwise_remfx_eq_imag_loud/"

def build_dry_wet_pair():
    index_config = []
    already_sampled = {i: False for i in range(1, 10)}
    for fname in os.listdir("./chat"):
        with open(f"./chat/{fname}", "r") as f:
            data = json.load(f)
        song_name = data['fname']
        raw_name = data['filename']
        index_config.append(fname)
        raw_path = f"{dry_path}/{song_name}/{song_name}_RAW/{raw_name}.flac"
        fx_chain = ast.literal_eval(data['fx_chain'])
        x_dry, sr = librosa.load(raw_path, sr=None, duration=10, mono=False)
        x_wet = x_dry.copy()
        num_of_fx = len(fx_chain)
        if already_sampled[num_of_fx]:
            continue
        already_sampled[num_of_fx] = True
        for fx in fx_chain:
            fx_name = fx['name']
            fx_params = fx['params']
            fx_function = fx_config['fx_function_dict'][fx_name]
            x_wet = fx_function(x_wet, **fx_params)
        os.makedirs("./wet", exist_ok=True)
        os.makedirs("./dry", exist_ok=True)
        sf.write(f"./wet/{fname.replace('.json', '.flac')}", x_wet.T, sr)
        sf.write(f"./dry/{fname.replace('.json', '.flac')}", x_dry.T, sr)
        if sum(list(already_sampled.values())) == 9:
            break
    with open("./index.json", "w") as f:
        json.dump(index_config, f)
    
if __name__ == "__main__":
    build_dry_wet_pair()

