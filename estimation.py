import const as C
import numpy as np
import os
import networks
from librosa.util import find_files
import torch


notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
triad_qualities = ["maj","min","aug","dim","sus4","sus2","7","maj7","min7","minmaj7","maj6","min6","dim7","hdim7"]


def id2signature(id_triad):
    if id_triad == C.N_CHORDS-1:
        return "N"
    note_root = notes[id_triad % 12]
    quality = triad_qualities[id_triad // 12]

    sig = note_root + ":" + quality
    return sig

def PreprocessSpec(x):
    x_log = np.log(np.maximum(x, 0.00001))
    return (x_log - np.mean(x_log)) / np.var(x_log)



def est(fold=1,model_name=''):
    base_path = "Datas/test"
    folder_name = f"fold_{fold}"
    folder_path = os.path.join(base_path, folder_name)
    folder_path += '/spec'
    list_feat =np.array(find_files(folder_path,ext="npy"))

    device = torch.device("cuda:0")
    # modelname = "baseline-4"
    model = torch.load(model_name)
    model.to(device)


    for f_feat in list_feat:

        f_feat_name = os.path.splitext(f_feat)[0]
        f_feat_name = os.path.basename(f_feat_name)
        path_estfile = os.path.join("Datas/test/" + f"fold_{fold}/lab/" + f_feat_name + ".lab")
        labfile = open(path_estfile, "w")
        print("Estimating: %s" % path_estfile)

        feat = np.load(f_feat)
        feature = np.abs(feat).T.astype(np.float32)
        feat = PreprocessSpec(feature)
        n_timestep = 108
        num_pad = n_timestep - (feat.shape[0] % n_timestep)
        feat = np.pad(feat, ((0, num_pad), (0, 0)), mode="constant", constant_values=0)

        num_instance = feat.shape[0] // n_timestep

        start_time = 0.0
        lines = []

        with torch.no_grad():
            model.eval()
            feat = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)
            for t in range(num_instance):
                self_attn_output, _ = model.self_attn_layers(feat[:, n_timestep * t:n_timestep * (t + 1), :])
                prediction, _ = model.output_layer(self_attn_output)
                # chords = torch.randint(169, ( 108,)).to(device)
                # chords=chords.unsqueeze(0)
                # prediction, _ = model(feat[:, n_timestep * t:n_timestep * (t + 1), :],chords,batchsize = 1)
                prediction = prediction.squeeze()

                for i in range(n_timestep):
                    if t == 0 and i == 0:
                        prev_chord = prediction[i].item()
                        continue
                    if prediction[i].item() != prev_chord:
                        lines.append(
                            '%.3f %.3f %s\n' % (start_time, C.hop_size / float(C.SR) * (n_timestep * t + i), id2signature(prev_chord)))
                        start_time = C.hop_size / float(C.SR) * (n_timestep * t + i)
                        prev_chord = prediction[i].item()
                    if t == num_instance - 1 and i + num_pad == n_timestep:
                        if start_time != C.hop_size / float(C.SR) * (n_timestep * t + i):
                            lines.append('%.3f %.3f %s\n' % (
                            start_time, C.hop_size / float(C.SR) * (n_timestep * t + i), id2signature(prev_chord)))
                        break
            for line in lines:
                labfile.write(line)


print(torch.cuda.is_available())
model_name = 'btc_student_simple1-1-13'
est(fold=1,model_name = model_name)



