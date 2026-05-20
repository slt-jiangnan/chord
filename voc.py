import mir_eval.chord as evalchord
import const

Quality = {
    'maj': 0,
    'min': 1,
    'aug': 0,
    'dim': 1,
    'sus4': 0,
    'sus2': 0,
    '7': 0,
    'maj7': 0,
    'min7': 1,
    'minmaj7': 1,
    'maj6': 0,
    'min6': 1,
    'dim7': 1,
    'hdim7': 1,
    'maj9': 0,
    'min9': 1,
    '9': 0,
    'b9': 0,
    '#9': 0,
    'min11': 1,
    '11': 0,
    '#11': 0,
    'maj13': 0,
    'min13': 1,
    '13': 0,
    'b13': 0,
    '1': 0,
    '5': 0,
    '': 0
}

SeventhType = {
    'maj': 0,
    'min': 0,
    'aug': 0,
    'dim': 0,
    'sus4': 0,
    'sus2': 0,
    '7': 1,
    'maj7': 2,
    'min7': 1,
    'minmaj7': 2,
    'maj6': 0,
    'min6': 0,
    'dim7': 1,
    'hdim7': 1,
    'maj9': 2,
    'min9': 1,
    '9': 0,
    'b9': 0,
    '#9': 0,
    'min11': 0,
    '11': 0,
    '#11': 0,
    'maj13': 0,
    'min13': 0,
    '13': 0,
    'b13': 0,
    '1': 0,
    '5': 0,
    '': 0
}



SevenQuality = {
    'maj':     0,
    'min':     1,
    'aug':     2,
    'dim':     3,
    'sus4':    4,
    'sus2':    5,
    '7':       0,
    'maj7':    0,
    'min7':    1,
    'minmaj7': 1,
    'maj6':    0,
    'min6':    1,
    'dim7':    3,
    'hdim7':   3,
    'maj9':    0,
    'min9':    1,
    '9':       0,
    'b9':      0,
    '#9':      0,
    'min11':   1,
    '11':      0,
    '#11':     0,
    'maj13':   0,
    'min13':   1,
    '13':      0,
    'b13':     0,
    '1':       6,
    '5':       7,
    '' :       0
}


AllQuality = {
    'maj':     0,
    'min':     1,
    'aug':     2,
    'dim':     3,
    'sus4':    4,
    'sus2':    5,
    '7':       6,
    'maj7':    7,
    'min7':    8,
    'minmaj7': 9,
    'maj6':    10,
    '6':       10,
    'min6':    11,
    'dim7':    12,
    'hdim7':   13,
    'maj9':    7,
    'min9':    8,
    '9':       6,
    'b9':      6,
    '#9':      6,
    'min11':   8,
    '11':      6,
    '#11':     6,
    'maj13':   7,
    'min13':   8,
    '13':      6,
    'b13':     6,
    '1':       0,
    '5':       0,
    '' :       0
}

Quality_121 = {
    'maj':     0,
    'min':     1,
    'aug':     2,
    'dim':     3,
    'sus4':    4,
    'sus2':    5,
    '7':       6,
    'maj7':    7,
    'min7':    8,
    'minmaj7': 7,
    'maj6':    9,
    '6':       9,
    'min6':    10,
    'dim7':    3,
    'hdim7':   3,
    'maj9':    7,
    'min9':    8,
    '9':       6,
    'b9':      6,
    '#9':      6,
    'min11':   8,
    '11':      6,
    '#11':     6,
    'maj13':   7,
    'min13':   8,
    '13':      6,
    'b13':     6,
    '1':       0,
    '5':       0,
    '' :       0
}

Quality_37 = {
    'maj':     0,
    'min':     1,
    'aug':     2,
    'dim':     2,
    'sus4':    2,
    'sus2':    2,
    '7':       2,
    'maj7':    2,
    'min7':    2,
    'minmaj7': 2,
    'maj6':    2,
    '6':       2,
    'min6':    2,
    'dim7':    2,
    'hdim7':   2,
    'maj9':    2,
    'min9':    2,
    '9':       2,
    'b9':      2,
    '#9':      2,
    'min11':   2,
    '11':      2,
    '#11':     2,
    'maj13':   2,
    'min13':   2,
    '13':      2,
    'b13':     2,
    '1':       2,
    '5':       2,
    '' :       0
}

quality_index_337 = {
    'maj':     0,
    'min':     1,
    'aug':     2,
    'dim':     3,
    'sus4':    4,
    'sus2':    5,
    '7':       6,
    'maj7':    7,
    'min7':    8,
    'minmaj7': 9,
    'maj6':    10,
    'min6':    11,
    'dim7':    12,
    'hdim7':   13,
    'maj9':    15,
    'min9':    15,
    '9':       15,
    'b9':      15,
    '#9':      15,
    'min11':   15,
    'maj(*3)': 15,
    '11':      15,
    '#11':     15,
    'maj13':   15,
    'min13':   15,
    '13':      15,
    'b13':     15,
    '1':       15,
    '5':       15,
    'maj/2':   15,
    'maj/6':   15,
    'min/2':   15,
    'maj/3':   15,
    'maj/4':   15,
    'min/5':   15,
    'min/b3':  15,
    '7/b7' :   15,
    'maj/5':   15,
    'min/b7':  15,
    'maj7/5':  15,
    'sus4(b7)':15,
    'sus4(b7,9)':15,
    '/5'       :15,
    'aug(b7)' :15,
    'min(9)'  :15,
    "min7(9)" :15,
    "maj(4)/3":15,
    "sus2/5"  :15,
    "min7(4)" :15,
    "maj7/3"  :15,
    "7/5"     :15,
    "min7/b3" :15,
    "11(13)"  :15,
    "dim(b13)":15,
    "(1,b3,b5,6)/b3":15,
    "(1,b3,b5,6)":15,
    "7/3":15,
    "7(b9)":15,
    "min7(4)/4":15,
    "min7/b7":15,
    "9(11)/11":15,
    "dim/b3" :15,
    "9/5" :15,
    "9(11)":15,
    "maj7/7":15,
    "9(11,13)":15,
    "maj7(9)" :15,
    "1/1"     :15,
    "maj(9)" :15,
    "min(9)/b7":15,
    "min(9)/6" :15,
    "min/b6"  :15,
    "min/6" :15,
    "maj9/3" :15,
    "(1)":15,
    "min7(11)":15,
    "maj/b7":15,
    "maj(*3,6)/6":15,
    "maj(*3)/5":15,
    "maj(*3,b5)/b5":15,
    "maj(6)/6":15,
    "maj(b5)/b5":15,
    "min(*b3)":15,
    "maj(*1)/5":15,
    "maj6(9)":15,
    "maj/7":15,
    "min7/6":15,
    "7/4" :15,
    "7/2" :15,
    '':        0
}

PitchChr = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
Triads = ['C:maj', 'Db:maj', 'D:maj', 'Eb:maj', 'E:maj', 'F:maj', 'Gb:maj', 'G:maj', 'Ab:maj', 'A:maj', 'Bb:maj',
          'B:maj', 'C:min', 'Db:min', 'D:min', 'Eb:min', 'E:min', 'F:min', 'Gb:min', 'G:min', 'Ab:min', 'A:min',
          'Bb:min', 'B:min', "N"]
OutputQualityList = ['maj','min','maj7','min7','7']
QualityMap = {
    "maj": 0,
    "min": 0,
    "maj7": 2,
    "min7": 1,
    "7": 1
}



def GetChordID(tone, ctype):
    if ctype < 0 or tone < 0:
        return -1
    return ctype * 12 + tone

def GetChordIDSign_all(sign):
    sp = evalchord.split(sign)
    pitch = sp[0]
    # print(pitch)
    quality = sp[1]
    # print(quality)
    if pitch == 'N' or pitch == 'X':
        return const.N_CHORDS - 1
    semitone = evalchord.pitch_class_to_semitone(pitch)
    # print(semitone)
    #quality_id = SevenQuality[quality]
    quality_id = quality_index_337[quality]
    #quality_id = Quality[quality]
    # print(quality_id)
    return quality_id * 12 + semitone

def GetChordIDSign(sign):
    if sign.endswith(':6'):
        root = sign[:-1]
        sign = root + 'maj6'
    sp = evalchord.split(sign)
    pitch = sp[0]
    # print(pitch)
    quality = sp[1]
    # print(quality)
    if pitch == 'N' or pitch == 'X':
        return const.N_CHORDS - 1
    semitone = evalchord.pitch_class_to_semitone(pitch)
    # print(semitone)
    #quality_id = SevenQuality[quality]
    quality_id = AllQuality[quality]
    #quality_id = Quality_121[quality]
    #quality_id = Quality_37[quality]
    #quality_id = Quality[quality]
    # print(quality_id)
    return quality_id * 12 + semitone

# def GetChordIDSign_all(sign):
#     bassnote = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B','Db','Eb','Gb','Ab','Bb','N','X']
#     if sign in bassnote:
#         sp = evalchord.split(sign)
#         pitch = sp[0]
#         quality = sp[1]
#     else:
#         pitch = str(sign).split(":")[0]
#         quality = str(sign).split(":")[-1]
#         #print(quality)
#         if len(pitch) >= 3:
#             sp = evalchord.split(sign)
#             pitch = sp[0]
#             quality = sp[1]
#     # sp = evalchord.split(sign)
#     # pitch = sp[0]
#     # quality = sp[1]
#     if pitch == 'N' or pitch == 'X':
#         return const.N_CHORDS -1
#     semitone = evalchord.pitch_class_to_semitone(pitch)
#     # print(semitone)
#     #quality_id = SevenQuality[quality]
#     #quality_id = AllQuality[quality]
#     #quality_id = Quality[quality]
#     if quality in quality_index_337:
#         quality_id = quality_index_337[quality]
#     else:
#         quality_id = 15
#     # print(quality_id)
#     return quality_id * 12 + semitone


def GetChordIDSign_easy(sign):
    sp = evalchord.split(sign)
    pitch = sp[0]
    # print(pitch)
    quality = sp[1]
    # print(quality)
    if pitch == 'N' or pitch == 'X':
        return const.N_CHORDS - 1
    semitone = evalchord.pitch_class_to_semitone(pitch)
    # print(semitone)
    #quality_id = SevenQuality[quality]
    quality_id = Quality[quality]
    #quality_id = Quality[quality]
    # print(quality_id)
    return quality_id * 12 + semitone



def GetBassFromSign(sign):
    sp = evalchord.split(sign)
    bass = sp[3]
    if bass == "1":
        return 0
    elif bass == "3" or bass == "b3":
        return 1
    elif bass == "5":
        return 2
    return -1


def GetQualityFromSign(sign):
    sp = evalchord.split(sign)
    quality = sp[1]
    if quality in QualityMap.keys():
        return QualityMap[quality]
    else:
        return -1


def TriadIsequal(sign1, sign2):
    sp1 = evalchord.split(sign1)
    sp2 = evalchord.split(sign2)
    root1 = sp1[0]
    root2 = sp2[0]
    quality1 = Quality[sp1[1]]
    quality2 = Quality[sp2[1]]
    return (root1 == root2) and (quality1 == quality2)



