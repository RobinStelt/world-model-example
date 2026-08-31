"""Ein winziges Weltmodell, komplett aus der Standardbibliothek.

Kein PyTorch, kein Gym, keine GPU. Ein Weltmodell ist ein Netz, das die
Regeln einer Umgebung aus Beobachtungen lernt - und danach Zukunft erzeugen
kann, ohne die Umgebung noch einmal anzufassen. Genau das steht hier in vier
Schritten als lesbarer Code:

    1. Sammeln     -> mit Zufallsschritten Beobachtungen aufnehmen
    2. Sehen       -> Autoencoder presst 49 Pixel in 8 Zahlen (den Zustand)
    3. Traeumen    -> Dynamiknetz lernt: Zustand + Aktion -> naechster Zustand
    4. Planen      -> im Traum durchprobieren, in der Welt nur den ersten Zug

Der Agent sieht nie Koordinaten, nur ein Bild. Wo er steht, wo die Waende
sind und wo das Ziel liegt, muss das Modell selbst aus Pixeln herausziehen.

Aufrufe:
    python weltmodell.py zeigen         Umgebung und Beobachtung ansehen
    python weltmodell.py sammeln        Uebergaenge aufnehmen -> daten.json
    python weltmodell.py trainieren     Autoencoder + Dynamik -> modell.json
    python weltmodell.py traeumen       Traum und Wirklichkeit nebeneinander
    python weltmodell.py messen         Vorhersagefehler ueber den Horizont
    python weltmodell.py planen         Planen im Traum vs. Orakel vs. Zufall
    python weltmodell.py warum          warum der Traum den Planer besser macht
    python weltmodell.py alles          alle vier Schritte hintereinander

Wo eine Zahl sinnvoll ist, nimmt das Kommando sie als Argument:
`planen 12` plant zwoelf Schritte weit, `messen 20` traeumt zwanzig Schritte
ohne Beobachtung, `sammeln 6000` nimmt mehr Daten auf.
"""

import json
import math
import os
import random
import sys
import time

DATEN = os.environ.get("WM_DATEN", "daten.json")
MODELL = os.environ.get("WM_MODELL", "modell.json")

LATENT = 8          # so viele Zahlen darf sich das Modell pro Bild merken
VERSTECKT_AE = 24   # Breite der versteckten Schicht im Autoencoder
VERSTECKT = 32      # Breite der versteckten Schicht im Dynamiknetz
MAX_SCHRITTE = 40   # danach bricht eine Episode ab

# --------------------------------------------------------------------------
# Die Umgebung
# --------------------------------------------------------------------------
#
# Ein Raum von 7x7 Feldern, aussen Wand. "Z" ist das Ziel, der Rest frei.
# Vier Aktionen: hoch, runter, links, rechts. Gegen eine Wand zu laufen ist
# erlaubt und aendert nichts - dieser Fall ist wichtig, denn ein Modell, das
# nur "Aktion verschiebt den Agenten" lernt, faellt genau daran auf die Nase.

KARTE = [
    "#######",
    "#..#..#",
    "#..#..#",
    "#.....#",
    "#.##..#",
    "#....Z#",
    "#######",
]
GROESSE = len(KARTE)
PIXEL = GROESSE * GROESSE  # Anzahl der Werte pro Bild; bei 7 × 7 also 49
AKTIONEN = ["hoch", "runter", "links", "rechts"]
VERSATZ = [(-1, 0), (1, 0), (0, -1), (0, 1)]

# Grauwerte der Beobachtung. Der Agent ist dunkler als das Ziel, das Ziel
# dunkler als die Wand - drei unterscheidbare Stufen in einem einzigen Bild.
GRAU_WAND = 1.0
GRAU_ZIEL = 0.6
GRAU_AGENT = 0.3
GRAU_FREI = 0.0

ZIEL = next((z, s) for z, zeile in enumerate(KARTE)
            for s, feld in enumerate(zeile) if feld == "Z")
FREIE_FELDER = [(z, s) for z, zeile in enumerate(KARTE)
                for s, feld in enumerate(zeile) if feld != "#"]


def start(zufall):
    """Setzt den Agenten auf ein zufaelliges freies Feld, nie aufs Ziel."""
    while True:
        pos = zufall.choice(FREIE_FELDER)
        if pos != ZIEL:
            return pos


def schritt(pos, aktion):
    """Ein Zug in der Welt: (Position, Aktion) -> (Position, Belohnung, fertig).

    Die Belohnung ist duenn - eine Eins auf dem Zielfeld, sonst nichts. Das
    ist bequem zu schreiben und macht spaeter das Planen schwer (siehe README).
    """
    dz, ds = VERSATZ[aktion]
    neu = (pos[0] + dz, pos[1] + ds)
    if KARTE[neu[0]][neu[1]] == "#":
        neu = pos                       # Wand: der Zug verpufft
    fertig = neu == ZIEL
    return neu, (1.0 if fertig else 0.0), fertig


def beobachtung(pos):
    """Rendert den Weltzustand als 49 Grauwerte - mehr sieht der Agent nicht."""
    bild = []
    for z, zeile in enumerate(KARTE):
        for s, feld in enumerate(zeile):
            if (z, s) == pos:
                bild.append(GRAU_AGENT)
            elif feld == "#":
                bild.append(GRAU_WAND)
            elif feld == "Z":
                bild.append(GRAU_ZIEL)
            else:
                bild.append(GRAU_FREI)
    return bild


def zeichne(bild):
    """Macht aus 49 Grauwerten wieder etwas, das man ansehen kann."""
    zeichen = []
    for wert in bild:
        if wert > 0.8:
            zeichen.append("#")
        elif wert > 0.45:
            zeichen.append("Z")
        elif wert > 0.15:
            zeichen.append("o")
        else:
            zeichen.append(".")
    return ["".join(zeichen[z * GROESSE:(z + 1) * GROESSE]) for z in range(GROESSE)]


def nebeneinander(bloecke, titel, abstand="    "):
    """Druckt mehrere ASCII-Bilder in einer Reihe, mit Ueberschriften."""
    kopf = abstand.join(t.ljust(GROESSE) for t in titel)
    zeilen = [kopf]
    for z in range(GROESSE):
        zeilen.append(abstand.join(b[z] for b in bloecke))
    return "\n".join(zeilen)


def agentenfeld(bild):
    """Rateschritt: Welches Feld haelt das Bild fuer den Agenten?

    Gebraucht wird das nur zum Messen. Der Decoder gibt verwaschene Grauwerte
    zurueck, kein sauberes "hier steht er". Also wird das Feld gesucht, dessen
    Wert dem Agentengrau am naechsten liegt - Wandfelder bleiben aussen vor,
    weil dort nie ein Agent stehen kann.
    """
    bestes, abstand = None, 1e9
    for z, s in FREIE_FELDER:
        d = abs(bild[z * GROESSE + s] - GRAU_AGENT)
        if d < abstand:
            bestes, abstand = (z, s), d
    return bestes


# --------------------------------------------------------------------------
# Schritt 1: Sammeln
# --------------------------------------------------------------------------

def sammle(anzahl, saat=1):
    """Laeuft zufaellig durch die Welt und schreibt jeden Uebergang mit.

    Ein Uebergang ist das gesamte Lernmaterial eines Weltmodells: Bild vorher,
    Aktion, Bild nachher, Belohnung, Ende ja/nein. Niemand sagt dem Modell,
    was eine Wand ist oder dass "hoch" die Zeile verringert.

    Die Zufallspolitik ist hier tragbar, weil der Raum winzig ist. In grossen
    Umgebungen ist sie das Kernproblem: Was der Sammler nie tut, kann das
    Modell nicht lernen - und der Planer laeuft spaeter genau dorthin.
    """
    zufall = random.Random(saat)
    uebergaenge = []
    episoden = 0
    ziele = 0
    while len(uebergaenge) < anzahl:
        pos = start(zufall)
        episoden += 1
        for _ in range(MAX_SCHRITTE):
            aktion = zufall.randrange(len(AKTIONEN))
            neu, belohnung, fertig = schritt(pos, aktion)
            uebergaenge.append({
                "vorher": beobachtung(pos),
                "aktion": aktion,
                "nachher": beobachtung(neu),
                "belohnung": belohnung,
                "fertig": 1.0 if fertig else 0.0,
            })
            pos = neu
            if fertig:
                ziele += 1
                break
            if len(uebergaenge) >= anzahl:
                break
    return uebergaenge, episoden, ziele


# --------------------------------------------------------------------------
# Die Netze: ein paar Zeilen Matrixarithmetik zu Fuss
# --------------------------------------------------------------------------

def schicht(ein, aus, aktivierung, zufall):
    """Eine vollverbundene Schicht samt Adam-Zustand.

    Die Startwerte kommen aus dem Xavier-Bereich (Glorot & Bengio 2010): zu
    grosse Gewichte druecken tanh sofort in die Saettigung, dort ist der
    Gradient null und nichts lernt mehr.
    """
    grenze = math.sqrt(6.0 / (ein + aus))
    return {
        "ein": ein, "aus": aus, "aktivierung": aktivierung,
        "W": [[zufall.uniform(-grenze, grenze) for _ in range(aus)] for _ in range(ein)],
        "b": [0.0] * aus,
        "dW": [[0.0] * aus for _ in range(ein)],
        "db": [0.0] * aus,
        "mW": [[0.0] * aus for _ in range(ein)],
        "vW": [[0.0] * aus for _ in range(ein)],
        "mb": [0.0] * aus,
        "vb": [0.0] * aus,
    }


def netz(groessen, aktivierungen, zufall):
    return [schicht(groessen[i], groessen[i + 1], aktivierungen[i], zufall)
            for i in range(len(aktivierungen))]


def _aktiviere(art, roh):
    if art == "tanh":
        return [math.tanh(w) for w in roh]
    if art == "sigmoid":
        return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, w)))) for w in roh]
    return list(roh)


def vorwaerts(netzwerk, x):
    """Berechnet die Ausgabe und merkt sich die Eingabe jeder Schicht.

    Der Cache ist kein Luxus: fuer den Gradienten eines Gewichts braucht man
    genau den Wert, der bei diesem Beispiel hineingeflossen ist.
    """
    cache = []
    for s in netzwerk:
        roh = list(s["b"])
        for wert, zeile in zip(x, s["W"]):
            if wert:                     # Nullpixel kosten so gar nichts
                for j in range(s["aus"]):
                    roh[j] += wert * zeile[j]
        y = _aktiviere(s["aktivierung"], roh)
        cache.append((x, y))
        x = y
    return x, cache


def rueckwaerts(netzwerk, cache, dy):
    """Kettenregel rueckwaerts durch alle Schichten, Gradienten aufaddieren."""
    for s, (x, y) in zip(reversed(netzwerk), reversed(cache)):
        if s["aktivierung"] == "tanh":
            dr = [g * (1.0 - w * w) for g, w in zip(dy, y)]
        elif s["aktivierung"] == "sigmoid":
            dr = [g * w * (1.0 - w) for g, w in zip(dy, y)]
        else:
            dr = list(dy)

        db, dW, W = s["db"], s["dW"], s["W"]
        for j in range(s["aus"]):
            db[j] += dr[j]
        dx = [0.0] * s["ein"]
        for i, wert in enumerate(x):
            zeile_dW, zeile_W = dW[i], W[i]
            summe = 0.0
            for j in range(s["aus"]):
                zeile_dW[j] += wert * dr[j]
                summe += zeile_W[j] * dr[j]
            dx[i] = summe
        dy = dx
    return dy


def adam(netzwerk, lr, t, b1=0.9, b2=0.999, eps=1e-8):
    """Adam (Kingma & Ba 2014), weil reines SGD hier drei Lernraten braucht.

    Adam skaliert jeden Parameter mit seiner eigenen bisherigen Gradienten-
    groesse. Fuer Pixel, die fast immer null sind, ist das der Unterschied
    zwischen "lernt" und "lernt nicht".
    """
    k1 = 1.0 - b1 ** t
    k2 = 1.0 - b2 ** t
    for s in netzwerk:
        for i in range(s["ein"]):
            W, dW, mW, vW = s["W"][i], s["dW"][i], s["mW"][i], s["vW"][i]
            for j in range(s["aus"]):
                g = dW[j]
                mW[j] = b1 * mW[j] + (1 - b1) * g
                vW[j] = b2 * vW[j] + (1 - b2) * g * g
                W[j] -= lr * (mW[j] / k1) / (math.sqrt(vW[j] / k2) + eps)
                dW[j] = 0.0
        for j in range(s["aus"]):
            g = s["db"][j]
            s["mb"][j] = b1 * s["mb"][j] + (1 - b1) * g
            s["vb"][j] = b2 * s["vb"][j] + (1 - b2) * g * g
            s["b"][j] -= lr * (s["mb"][j] / k1) / (math.sqrt(s["vb"][j] / k2) + eps)
            s["db"][j] = 0.0


def abklingen(lr, epoche, epochen):
    """Lernrate linear auf ein Fuenftel herunterfahren.

    Mit fester Lernrate springt die Trefferquote am Ende zwischen 88 und 100
    Prozent hin und her: Adam macht immer noch grosse Schritte, obwohl nur
    noch Feinheiten fehlen. Das Abklingen kostet drei Zeilen und macht den
    Schlusszustand reproduzierbar.
    """
    if epochen < 2:
        return lr
    return lr * (1.0 - 0.8 * epoche / float(epochen - 1))


# --------------------------------------------------------------------------
# Schritt 2: Sehen - der Autoencoder
# --------------------------------------------------------------------------

def zentriere(modell, bild):
    """Zieht das Durchschnittsbild ab, bevor der Encoder das Bild sieht.

    Ohne diesen Schritt lernt hier nichts, und der Grund ist unscheinbar: In
    fast jedem Pixel steht immer derselbe Wert - die Waende bewegen sich nie.
    Diese Konstanten treiben die gewichtete Summe im Encoder so weit ins
    Positive oder Negative, dass tanh bei +-1 klebt. Dort ist die Ableitung
    null, also kommt kein Gradient mehr zurueck, und das einzige Pixel, auf
    das es ankommt - der Agent - wird nie gelernt. Nach dem Abziehen bleibt
    im Bild nur noch das stehen, was sich tatsaechlich aendert.
    """
    return [a - b for a, b in zip(bild, modell["mittel"])]


def kodiere(modell, bild):
    """49 Pixel -> 8 Zahlen. Diese acht Zahlen sind der Zustand der Welt."""
    z, _ = vorwaerts(modell["encoder"], zentriere(modell, bild))
    return z


def dekodiere(modell, z):
    """8 Zahlen -> 49 Pixel. Nur zum Zuschauen; zum Planen braucht es das nicht."""
    bild, _ = vorwaerts(modell["decoder"], z)
    return bild


def trainiere_autoencoder(uebergaenge, epochen, lr, saat=2, still=False):
    """Presst jedes Bild durch einen Engpass von acht Zahlen und wieder zurueck.

    Der Trick ist der Engpass. Wer 49 Pixel durch 8 Zahlen schicken und dann
    rekonstruieren muss, kann nicht abspeichern - er muss zusammenfassen. Die
    Karte ist immer dieselbe, veraenderlich ist nur die Agentenposition; also
    lernt der Engpass im Kern eine Koordinate. Niemand hat ihm das gesagt.
    """
    zufall = random.Random(saat)
    encoder = netz([PIXEL, VERSTECKT_AE, LATENT], ["tanh", "tanh"], zufall)
    decoder = netz([LATENT, VERSTECKT_AE, PIXEL], ["tanh", "sigmoid"], zufall)
    bilder = [u["vorher"] for u in uebergaenge]

    mittel = [sum(b[i] for b in bilder) / len(bilder) for i in range(PIXEL)]
    modell = {"encoder": encoder, "decoder": decoder, "mittel": mittel}

    t = 0
    for epoche in range(epochen):
        lr_jetzt = abklingen(lr, epoche, epochen)
        zufall.shuffle(bilder)
        fehler = 0.0
        for bild in bilder:
            z, cache_e = vorwaerts(encoder, zentriere(modell, bild))
            aus, cache_d = vorwaerts(decoder, z)
            d = [(a - b) * 2.0 / PIXEL for a, b in zip(aus, bild)]
            fehler += sum((a - b) ** 2 for a, b in zip(aus, bild)) / PIXEL
            dz = rueckwaerts(decoder, cache_d, d)
            rueckwaerts(encoder, cache_e, dz)
            t += 1
            adam(decoder, lr_jetzt, t)
            adam(encoder, lr_jetzt, t)
        if not still:
            print("  Epoche %2d  Rekonstruktionsfehler %.5f   Agent gefunden %.1f%%"
                  % (epoche + 1, fehler / len(bilder), 100.0 * quote(modell, bilder)))
    return modell


def quote(modell, bilder, stichprobe=300):
    """Anteil der Bilder, deren Rekonstruktion den Agenten aufs richtige Feld setzt.

    Der Rekonstruktionsfehler allein taeuscht: Ein Autoencoder, der nur die
    Karte auswendig lernt und den Agenten weglaesst, liegt schon bei 0,0018 -
    das eine Pixel faellt in einem Mittel ueber neunundvierzig kaum auf.
    Deshalb wird zusaetzlich gezaehlt, worauf es ankommt.
    """
    treffer = 0
    probe = bilder[:stichprobe]
    for bild in probe:
        wieder = dekodiere(modell, kodiere(modell, bild))
        treffer += 1 if agentenfeld(wieder) == agentenfeld(bild) else 0
    return treffer / float(len(probe))


# --------------------------------------------------------------------------
# Schritt 3: Traeumen - das Dynamiknetz
# --------------------------------------------------------------------------
#
# Das eigentliche Weltmodell. Eingabe: der Zustand (8 Zahlen) und die Aktion
# (4 Zahlen, one-hot). Ausgabe: der naechste Zustand, die Belohnung und ob
# die Episode endet. Alles drei wird gebraucht, wenn spaeter geplant wird.

def dynamik_eingabe(z, aktion):
    einheit = [0.0] * len(AKTIONEN)
    einheit[aktion] = 1.0
    return list(z) + einheit


def dynamik_ausgabe(roh):
    """Trennt die lineare Ausgabe in Zustand, Belohnung und Endsignal auf."""
    z = [math.tanh(w) for w in roh[:LATENT]]
    r = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, roh[LATENT]))))
    f = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, roh[LATENT + 1]))))
    return z, r, f


def trainiere_dynamik(modell, uebergaenge, epochen, lr, saat=3, still=False,
                      belohnungsgewicht=10.0):
    """Lernt (Zustand, Aktion) -> (naechster Zustand, Belohnung, Ende).

    Wichtig: die Zielzustaende kommen aus dem schon fertigen Encoder. Das
    Dynamiknetz sieht nie ein Pixel, es rechnet nur noch im Kleinen. Genau
    dieser Bruch macht Weltmodelle brauchbar - Planen kostet dann acht Zahlen
    statt neunundvierzig.

    Die Belohnung bekommt mehr Gewicht als der Zustand. Sie ist in weniger
    als zwei Prozent der Daten ungleich null; ohne Gegengewicht lernt das
    Netz, immer null zu sagen, und liegt damit fast immer richtig.
    """
    zufall = random.Random(saat)
    dyn = netz([LATENT + len(AKTIONEN), VERSTECKT, LATENT + 2],
               ["tanh", "linear"], zufall)

    paare = []
    for u in uebergaenge:
        paare.append((
            dynamik_eingabe(kodiere(modell, u["vorher"]), u["aktion"]),
            kodiere(modell, u["nachher"]),
            u["belohnung"], u["fertig"],
        ))

    t = 0
    for epoche in range(epochen):
        lr_jetzt = abklingen(lr, epoche, epochen)
        zufall.shuffle(paare)
        f_z = f_r = 0.0
        for x, ziel_z, ziel_r, ziel_f in paare:
            roh, cache = vorwaerts(dyn, x)
            z, r, f = dynamik_ausgabe(roh)

            dz = [(a - b) * 2.0 / LATENT for a, b in zip(z, ziel_z)]
            droh = [g * (1.0 - w * w) for g, w in zip(dz, z)]
            droh.append(belohnungsgewicht * (r - ziel_r) * r * (1.0 - r))
            droh.append(belohnungsgewicht * (f - ziel_f) * f * (1.0 - f))
            rueckwaerts(dyn, cache, droh)

            f_z += sum((a - b) ** 2 for a, b in zip(z, ziel_z)) / LATENT
            f_r += (r - ziel_r) ** 2
            t += 1
            adam(dyn, lr_jetzt, t)
        if not still:
            print("  Epoche %2d  Zustandsfehler %.5f  Belohnungsfehler %.5f"
                  % (epoche + 1, f_z / len(paare), f_r / len(paare)))
    return dyn


def traumschritt(modell, z, aktion):
    """Ein Schritt in der Vorstellung. Die Umgebung wird nicht gefragt."""
    roh, _ = vorwaerts(modell["dynamik"], dynamik_eingabe(z, aktion))
    return dynamik_ausgabe(roh)


# --------------------------------------------------------------------------
# Schritt 4: Planen
# --------------------------------------------------------------------------

def plane(modell, z, horizont, versuche, zufall, gamma=0.95):
    """Random Shooting: Aktionsfolgen wuerfeln, im Traum bewerten, beste nehmen.

    Der billigste brauchbare Planer. Er wuerfelt `versuche` Aktionsfolgen der
    Laenge `horizont`, spielt jede im Modell durch, summiert die vorher-
    gesagten Belohnungen und gibt die erste Aktion der besten Folge zurueck.
    Danach wird neu geplant (Model Predictive Control), damit sich Fehler des
    Modells nicht ueber die ganze Episode aufaddieren.

    Ohne Weltmodell waere derselbe Planer nutzlos: Er braucht eine Zukunft,
    die er durchprobieren kann, und die echte Umgebung gibt sie nicht her.
    """
    beste_folge, bester_wert = None, -1e9
    for _ in range(versuche):
        folge = [zufall.randrange(len(AKTIONEN)) for _ in range(horizont)]
        zt = z
        wert = 0.0
        lebt = 1.0
        for k, a in enumerate(folge):
            zt, r, f = traumschritt(modell, zt, a)
            wert += (gamma ** k) * r * lebt
            lebt *= (1.0 - f)          # nach dem vorhergesagten Ende zaehlt nichts mehr
        if wert > bester_wert:
            beste_folge, bester_wert = folge, wert
    return beste_folge[0], bester_wert


def plane_mit_orakel(pos, horizont, versuche, zufall, gamma=0.95):
    """Derselbe Planer, aber mit der echten Umgebung als Modell.

    Das ist die Obergrenze: So gut kann Random Shooting hier bestenfalls
    sein. Der Abstand zwischen dieser Zeile und dem Traumplaner ist genau
    das, was das Weltmodell noch nicht kann.
    """
    beste, bester_wert = 0, -1e9
    for _ in range(versuche):
        folge = [zufall.randrange(len(AKTIONEN)) for _ in range(horizont)]
        p = pos
        wert = 0.0
        for k, a in enumerate(folge):
            p, r, f = schritt(p, a)
            wert += (gamma ** k) * r
            if f:
                break
        if wert > bester_wert:
            beste, bester_wert = folge[0], wert
    return beste, bester_wert


# --------------------------------------------------------------------------
# Speichern und Laden
# --------------------------------------------------------------------------

def schlank(netzwerk):
    """Nur Gewichte auf die Platte - der Adam-Zustand wird nicht gebraucht."""
    return [{"ein": s["ein"], "aus": s["aus"], "aktivierung": s["aktivierung"],
             "W": s["W"], "b": s["b"]} for s in netzwerk]


def voll(daten):
    netzwerk = []
    for s in daten:
        neu = dict(s)
        neu["dW"] = [[0.0] * s["aus"] for _ in range(s["ein"])]
        neu["db"] = [0.0] * s["aus"]
        neu["mW"] = [[0.0] * s["aus"] for _ in range(s["ein"])]
        neu["vW"] = [[0.0] * s["aus"] for _ in range(s["ein"])]
        neu["mb"] = [0.0] * s["aus"]
        neu["vb"] = [0.0] * s["aus"]
        netzwerk.append(neu)
    return netzwerk


def lade_modell():
    if not os.path.exists(MODELL):
        print("Kein Modell gefunden. Erst 'python weltmodell.py trainieren' laufen lassen.")
        sys.exit(1)
    with open(MODELL, "r", encoding="utf-8") as f:
        roh = json.load(f)
    return {"encoder": voll(roh["encoder"]), "decoder": voll(roh["decoder"]),
            "dynamik": voll(roh["dynamik"]), "mittel": roh["mittel"]}


def lade_daten():
    if not os.path.exists(DATEN):
        print("Keine Daten gefunden. Erst 'python weltmodell.py sammeln' laufen lassen.")
        sys.exit(1)
    with open(DATEN, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Kommandos
# --------------------------------------------------------------------------

def kommando_zeigen():
    zufall = random.Random(7)
    pos = start(zufall)
    print("Die Welt (# Wand, Z Ziel, o Agent) - und mehr sieht der Agent nicht:\n")
    print(nebeneinander([zeichne(beobachtung(pos))], ["Start"]))
    print("\nDrei Zufallsschritte:")
    for _ in range(3):
        aktion = zufall.randrange(len(AKTIONEN))
        neu, belohnung, fertig = schritt(pos, aktion)
        hinweis = "   (gegen die Wand)" if neu == pos else ""
        print("\n%-7s -> Belohnung %.0f%s" % (AKTIONEN[aktion], belohnung, hinweis))
        print(nebeneinander([zeichne(beobachtung(neu))], [AKTIONEN[aktion]]))
        pos = neu
    print("\nAls Zahlen sieht der Agent das hier (die ersten 14 von 49 Pixeln):")
    print(" ".join("%.1f" % w for w in beobachtung(pos)[:14]))


def kommando_sammeln(anzahl=3000):
    t0 = time.time()
    uebergaenge, episoden, ziele = sammle(anzahl)
    with open(DATEN, "w", encoding="utf-8") as f:
        json.dump(uebergaenge, f)
    treffer = sum(1 for u in uebergaenge if u["belohnung"] > 0)
    print("%d Uebergaenge aus %d Episoden in %.1fs -> %s"
          % (len(uebergaenge), episoden, time.time() - t0, DATEN))
    print("Ziel zufaellig erreicht in %d Episoden; %d von %d Uebergaengen tragen "
          "eine Belohnung (%.1f%%)."
          % (ziele, treffer, len(uebergaenge), 100.0 * treffer / len(uebergaenge)))


def kommando_trainieren(ae_epochen=16, dyn_epochen=20, lr=0.01):
    uebergaenge = lade_daten()
    print("Autoencoder: %d Pixel -> %d Zahlen -> %d Pixel, %d Bilder"
          % (PIXEL, LATENT, PIXEL, len(uebergaenge)))
    t0 = time.time()
    modell = trainiere_autoencoder(uebergaenge, ae_epochen, lr)
    print("  fertig in %.0fs\n" % (time.time() - t0))

    print("Dynamik: %d Zahlen + Aktion -> %d Zahlen + Belohnung + Ende"
          % (LATENT, LATENT))
    t0 = time.time()
    modell["dynamik"] = trainiere_dynamik(modell, uebergaenge, dyn_epochen, lr)
    print("  fertig in %.0fs\n" % (time.time() - t0))

    with open(MODELL, "w", encoding="utf-8") as f:
        json.dump({"encoder": schlank(modell["encoder"]),
                   "decoder": schlank(modell["decoder"]),
                   "dynamik": schlank(modell["dynamik"]),
                   "mittel": modell["mittel"]}, f)
    print("Modell gespeichert: %s" % MODELL)


def kommando_traeumen(schritte=6, saat=11):
    modell = lade_modell()
    zufall = random.Random(saat)
    pos = start(zufall)
    z = kodiere(modell, beobachtung(pos))

    print("Links die Welt, rechts der Traum. Ab jetzt bekommt das Modell keine")
    print("Beobachtung mehr - es traeumt auf seiner eigenen Vorhersage weiter.\n")
    print(nebeneinander([zeichne(beobachtung(pos)), zeichne(dekodiere(modell, z))],
                        ["Welt", "Traum"]))
    for i in range(schritte):
        aktion = zufall.randrange(len(AKTIONEN))
        pos, belohnung, fertig = schritt(pos, aktion)
        z, r, f = traumschritt(modell, z, aktion)
        print("\n%d. %-7s Belohnung echt %.0f / getraeumt %.2f   "
              "Ende echt %d / getraeumt %.2f"
              % (i + 1, AKTIONEN[aktion], belohnung, r, int(fertig), f))
        print(nebeneinander([zeichne(beobachtung(pos)), zeichne(dekodiere(modell, z))],
                            ["Welt", "Traum"]))
        if fertig:
            break


def kommando_messen(horizont=10, episoden=200, saat=23):
    """Wie weit traegt der Traum? Fehler und Trefferquote nach Schrittzahl."""
    modell = lade_modell()
    zufall = random.Random(saat)
    fehler = [0.0] * horizont
    treffer = [0] * horizont
    fehler_stur = [0.0] * horizont
    treffer_stur = [0] * horizont
    zaehler = [0] * horizont

    for _ in range(episoden):
        pos = start(zufall)
        erstes_bild = beobachtung(pos)
        z = kodiere(modell, erstes_bild)
        for k in range(horizont):
            aktion = zufall.randrange(len(AKTIONEN))
            pos, _, fertig = schritt(pos, aktion)
            z, _, _ = traumschritt(modell, z, aktion)
            echt = beobachtung(pos)
            traum = dekodiere(modell, z)
            fehler[k] += sum((a - b) ** 2 for a, b in zip(traum, echt)) / PIXEL
            treffer[k] += 1 if agentenfeld(traum) == pos else 0
            # Vergleichslinie: ein Modell, das behauptet, nichts aendere sich
            fehler_stur[k] += sum((a - b) ** 2 for a, b in zip(erstes_bild, echt)) / PIXEL
            treffer_stur[k] += 1 if agentenfeld(erstes_bild) == pos else 0
            zaehler[k] += 1
            if fertig:
                break

    print("Vorhergesagt wird ohne jede Beobachtung, nur aus dem ersten Bild.")
    print("'Position' heisst: das getraeumte Bild zeigt den Agenten auf dem")
    print("richtigen Feld. 'Starr' ist ein Modell, das behauptet, nichts")
    print("aendere sich - die Latte, die ein Weltmodell reissen kann.\n")
    print("Schritt  Pixelfehler   Position     Starr: Pixel   Position")
    print("-" * 60)
    for k in range(horizont):
        if not zaehler[k]:
            break
        print("%5d    %11.5f   %5.1f%%      %11.5f     %5.1f%%"
              % (k + 1, fehler[k] / zaehler[k], 100.0 * treffer[k] / zaehler[k],
                 fehler_stur[k] / zaehler[k], 100.0 * treffer_stur[k] / zaehler[k]))


def kommando_planen(horizont=6, episoden=20, versuche=100, saat=31):
    modell = lade_modell()
    print("Model Predictive Control: %d Aktionsfolgen der Laenge %d wuerfeln,"
          % (versuche, horizont))
    print("im Traum bewerten, den ersten Zug ausfuehren, neu planen.\n")

    ergebnisse = []
    for name in ("Weltmodell", "Orakel", "Zufall"):
        zufall = random.Random(saat)
        erfolge, schritte_gesamt = 0, 0
        t0 = time.time()
        for _ in range(episoden):
            pos = start(zufall)
            z = kodiere(modell, beobachtung(pos)) if name == "Weltmodell" else None
            for n in range(MAX_SCHRITTE):
                if name == "Weltmodell":
                    aktion, _ = plane(modell, z, horizont, versuche, zufall)
                elif name == "Orakel":
                    aktion, _ = plane_mit_orakel(pos, horizont, versuche, zufall)
                else:
                    aktion = zufall.randrange(len(AKTIONEN))
                pos, _, fertig = schritt(pos, aktion)
                if name == "Weltmodell":
                    # Neu einlesen statt weitertraeumen: MPC korrigiert sich
                    # bei jedem Zug an der Wirklichkeit.
                    z = kodiere(modell, beobachtung(pos))
                if fertig:
                    erfolge += 1
                    schritte_gesamt += n + 1
                    break
            else:
                schritte_gesamt += MAX_SCHRITTE
        ergebnisse.append((name, erfolge, schritte_gesamt / float(episoden),
                           time.time() - t0))

    print("Planer        Ziel erreicht   Schritte im Mittel   Zeit")
    print("-" * 58)
    for name, erfolge, mittel, dauer in ergebnisse:
        print("%-12s  %3d/%-3d          %6.1f            %6.1fs"
              % (name, erfolge, episoden, mittel, dauer))


def entfernungen():
    """Kuerzeste Wege zum Ziel per Breitensuche - nur zum Auswerten.

    Der Agent bekommt diese Zahlen nie zu sehen. Sie dienen allein dazu,
    Messwerte nach Entfernung zu sortieren.
    """
    offen = [ZIEL]
    weite = {ZIEL: 0}
    while offen:
        p = offen.pop(0)
        for dz, ds in VERSATZ:
            n = (p[0] - dz, p[1] - ds)
            if KARTE[n[0]][n[1]] != "#" and n not in weite:
                weite[n] = weite[p] + 1
                offen.append(n)
    return weite


def kommando_warum(horizont=6, wiederholungen=30, versuche=100, saat=41):
    """Warum der Traumplaner die echte Umgebung schlaegt.

    Die kurze Antwort: weil er sich irrt. Jenseits des Horizonts findet der
    Planer in der Wirklichkeit gar keine Belohnung mehr und wuerfelt; das
    Modell dagegen sagt kleine Belohnungen voraus, wo keine sind, und trifft
    damit zufaellig die richtige Richtung. Beide Haelften werden hier gemessen.
    """
    modell = lade_modell()
    weite = entfernungen()
    fern = [p for p in FREIE_FELDER if weite[p] > horizont]

    print("Bester Wert, den der Planer in %d Folgen der Laenge %d findet:\n"
          % (versuche, horizont))
    print("Entfernung   im Traum      in der Wirklichkeit")
    print("-" * 50)
    for p in sorted(FREIE_FELDER, key=lambda x: weite[x]):
        if p == ZIEL:
            continue
        z_traum = random.Random(saat)
        z_echt = random.Random(saat)
        _, wert_traum = plane(modell, kodiere(modell, beobachtung(p)),
                              horizont, versuche, z_traum)
        _, wert_echt = plane_mit_orakel(p, horizont, versuche, z_echt)
        print("%7d      %10.6f    %10.6f" % (weite[p], wert_traum, wert_echt))

    print("\nUnd was das fuer die Zugwahl bedeutet, auf den %d Feldern, die"
          % len(fern))
    print("weiter als %d Schritte entfernt sind (%d Zuege je Planer):\n"
          % (horizont, wiederholungen * len(fern)))
    print("Planer        Zug verkuerzt den Weg zum Ziel")
    print("-" * 46)
    for name in ("Weltmodell", "Orakel"):
        zufall = random.Random(saat)
        naeher = gesamt = 0
        for _ in range(wiederholungen):
            for p in fern:
                if name == "Weltmodell":
                    aktion, _ = plane(modell, kodiere(modell, beobachtung(p)),
                                      horizont, versuche, zufall)
                else:
                    aktion, _ = plane_mit_orakel(p, horizont, versuche, zufall)
                neu, _, _ = schritt(p, aktion)
                naeher += 1 if weite[neu] < weite[p] else 0
                gesamt += 1
        print("%-12s  %5.1f%%" % (name, 100.0 * naeher / gesamt))


def kommando_alles():
    kommando_sammeln()
    print("")
    kommando_trainieren()
    print("")
    kommando_messen()
    print("")
    kommando_planen()


def main():
    kommandos = {
        "zeigen": kommando_zeigen,
        "sammeln": kommando_sammeln,
        "trainieren": kommando_trainieren,
        "traeumen": kommando_traeumen,
        "messen": kommando_messen,
        "planen": kommando_planen,
        "warum": kommando_warum,
        "alles": kommando_alles,
    }
    if len(sys.argv) < 2 or sys.argv[1] not in kommandos:
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) < 2 else 1)
    try:
        zahlen = [int(a) for a in sys.argv[2:]]
    except ValueError:
        print("Zusaetzliche Argumente muessen Zahlen sein, z. B. 'planen 12'.")
        sys.exit(1)
    kommandos[sys.argv[1]](*zahlen)


if __name__ == "__main__":
    main()
