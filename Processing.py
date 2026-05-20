import os
import librosa
import torch
from librosa.core import cqt
import const as C
from librosa.core import load
import numpy as np
import pyrubberband as pyrb
import voc

def LoadLabelArr(labfile, hop_size=C.hop_size):
    f = open(labfile)
    line = f.readline()
    labarr = np.zeros(800 * C.SR // hop_size, dtype="int32")
    while line != "" and line.isspace() == False:
        items = line.split()
        st = int(round(float(items[0]) * C.SR / hop_size))
        ed = int(round(float(items[1]) * C.SR / hop_size))
        lab = voc.GetChordIDSign(items[2])
        labarr[st:ed] = lab
        line = f.readline()
    return labarr[:ed]

def shift_lab(lab,shift):
    newlab = np.array(lab)
    for i in range(len(lab)):
        temp = lab[i] % 12
        if shift < 0 and lab[i] < abs(shift):
            newlab[i] = 12 + lab[i] + shift
        elif lab[i] < 132:
            newlab[i] = (lab[i] + shift) % 12 + lab[i] - temp
        else:
            lab[i] = 132
    return newlab

# def shift_lab(lab,shift):
#     newlab = np.array(lab)
#     for i in range(len(lab)):
#         temp = lab[i] % 12
#         if shift < 0 and lab[i] < abs(shift):
#             newlab[i] = 12 + lab[i] + shift
#         elif lab[i] < 36:
#             newlab[i] = (lab[i] + shift) % 12 + lab[i] - temp
#         else:
#             lab[i] = 36
#     return newlab



def Processing(audio_path='',lab_path='',spec_save_path='',lab_save_path=''):
    audiofilelist = os.listdir(audio_path)
    labfilelist = os.listdir(lab_path)
    shift_factors = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]

    for audiofile,labfile in zip(audiofilelist,labfilelist):
        audiofile_name = audiofile.split(".")[0]
        print(audiofile_name)
        # if not os.path.exists(os.path.join(spec_save_path,audiofile_name)):
        #     spec_file = os.makedirs(os.path.join(spec_save_path,audiofile_name))
        #     lab_file = os.makedirs(os.path.join(lab_save_path,audiofile_name))

        org_wav,sr =librosa.load(os.path.join(audio_path,audiofile), sr = C.SR)
        org_lab = LoadLabelArr(os.path.join(lab_path,labfile))

        if not os.path.exists(os.path.join(lab_save_path, audiofile_name)):
            os.makedirs(os.path.join(lab_save_path, audiofile_name))

        for shift_factor in shift_factors:
            idx = 0
            x = librosa.effects.pitch_shift(org_wav, sr=sr ,n_steps=shift_factor)
            feature = librosa.cqt(x ,sr=C.SR, n_bins=C.n_bins, bins_per_octave=C.bins_per_octave, hop_length=C.hop_size)
            minsz = min(feature.shape[1],org_lab.shape[0])
            feature = feature[:,:minsz]
            lab = org_lab[:minsz]

            lab = shift_lab(lab,shift_factor)
            aug ='%i'%(shift_factor)
            l = 0

            while l + C.DECODER_TRAIN_SEQLEN <= feature.shape[1]:
                curr_feature = feature[:,l:l+C.DECODER_TRAIN_SEQLEN]
                curr_lab = lab[l:l+C.DECODER_TRAIN_SEQLEN]
                l += C.DECODER_TRAIN_SEQLEN // 2
                filename =audiofile_name +"_" + aug +"_" + str(idx) + ".npy"
                #np.save(os.path.join(spec_save_path,audiofile_name,filename),curr_feature)
                np.save(os.path.join(lab_save_path,audiofile_name,filename),curr_lab)
                idx += 1


if __name__ == "__main__":
    base_path = "Datas/train"
    for i in range(1, 6):
        folder_name = f"fold_{i}"
        folder_path = os.path.join(base_path, folder_name)
        audio_path = os.path.join(folder_path,'music')
        lab_path = os.path.join(folder_path, 'chordlab')
        spec_path = os.path.join(folder_path,'spec')
        lab_save_path = os.path.join(folder_path, 'lab_37')

        Processing(audio_path,lab_path,spec_path,lab_save_path)