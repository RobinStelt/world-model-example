# Weltmodell von Hand

Ein Weltmodell in einer Datei, ohne Framework, ohne PyTorch, ohne GPU, nur
Python-Standardbibliothek. Zweck ist nicht Produktionsreife, sondern
Durchschaubarkeit: Ein Agent sieht 49 Graupixel, lernt daraus die Regeln
seiner Umgebung und plant anschließend in seiner eigenen Vorstellung, statt
die Umgebung zu fragen.

Das Modell bekommt nie eine Koordinate zu sehen. Wo der Agent steht, wo die
Wände sind und wo es eine Belohnung gibt, muss es aus Bildern herausziehen.

## Voraussetzungen

Python ab 3.6, keine pip-Pakete. Getestet mit Python 3.8.10 unter Windows.

## Benutzung

```bash
python weltmodell.py zeigen        # Umgebung und Beobachtung ansehen
python weltmodell.py sammeln       # 3000 Übergänge aufnehmen -> daten.json
python weltmodell.py trainieren    # Autoencoder + Dynamiknetz -> modell.json
python weltmodell.py traeumen      # Traum und Wirklichkeit nebeneinander
python weltmodell.py messen        # Vorhersagefehler über den Horizont
python weltmodell.py planen        # Traum vs. echte Umgebung vs. Zufall
python weltmodell.py warum         # warum der Traum den Planer besser macht
python weltmodell.py alles         # alle vier Schritte hintereinander
```

Wo eine Zahl sinnvoll ist, nimmt das Kommando sie als Argument: `planen 12`
plant zwölf Schritte weit, `messen 20` träumt zwanzig Schritte ohne
Beobachtung, `sammeln 6000` nimmt mehr Daten auf.

Ein vollständiger Durchlauf dauert 2 Minuten 12 Sekunden, davon 96 Sekunden
für den Autoencoder. Alles ist gesät, zwei Läufe liefern dieselben Zahlen.

## Die Welt

Ein Raum aus 7×7 Feldern. `#` ist Wand, `Z` das Ziel, `o` der Agent:

```
#######
#..#..#
#..#..#
#..o..#
#.##..#
#....Z#
#######
```

Vier Aktionen, eine Belohnung von 1 auf dem Zielfeld, sonst nichts. Als
Beobachtung bekommt der Agent genau dieses Bild als 49 Grauwerte: Wand 1,0,
Ziel 0,6, er selbst 0,3.

Die Zufallspolitik beim Sammeln erreicht das Ziel in 38 von 94 Episoden.
1,3 Prozent der 3000 Übergänge tragen überhaupt eine Belohnung. Mit dieser
Ausbeute muss das Modell auskommen.

## Die vier Schritte

| Schritt | Funktion | Worum es geht |
| --- | --- | --- |
| 1. Sammeln | `sammle` | zufällig laufen, jeden Übergang mitschreiben |
| 2. Sehen | `trainiere_autoencoder` | 49 Pixel durch 8 Zahlen pressen und zurück |
| 3. Träumen | `trainiere_dynamik` | Zustand + Aktion → nächster Zustand, Belohnung, Ende |
| 4. Planen | `plane` | Aktionsfolgen im Traum durchspielen, den besten ersten Zug ausführen |

Schritt 3 ist der Kern. Das Dynamiknetz sieht kein einziges Pixel, es rechnet
nur noch auf den acht Zahlen aus Schritt 2. Genau dieser Bruch macht die Sache
brauchbar: Planen kostet dann acht Zahlen statt neunundvierzig.

So sieht der Traum aus. Links die Welt, rechts das, was das Modell sich
vorstellt, nachdem es die letzte Beobachtung vor zwei Zügen gesehen hat:

```
2. rechts  Belohnung echt 0 / getraeumt 0.00
Welt       Traum
#######    #######
#..#..#    #..#..#
#..#..#    #..#..#
#.....#    #.....#
#.##.o#    #.##.o#
#....Z#    #....Z#
#######    #######
```

## Wie weit trägt der Traum

`messen` gibt dem Modell ein Bild und danach nur noch Aktionen. Gezählt wird,
ob der geträumte Agent auf dem richtigen Feld steht. Zum Vergleich läuft ein
starres Modell mit, das behauptet, nichts ändere sich – das ist die Latte, die ein
Weltmodell reißen kann.

| Schritt | Position richtig | Pixelfehler | starres Modell |
| --- | --- | --- | --- |
| 1 | 95,0 % | 0,00014 | 35,0 % |
| 3 | 92,7 % | 0,00027 | 27,1 % |
| 5 | 83,6 % | 0,00052 | 16,9 % |
| 10 | 71,3 % | 0,00091 | 16,0 % |

Der Traum zerfällt langsam, und er zerfällt vorhersehbar. Deshalb plant der
Agent später nur sechs Schritte weit und liest danach wieder die Wirklichkeit
ein.

## Planen

`planen` würfelt 100 Aktionsfolgen, bewertet jede im Traum, führt den ersten
Zug der besten aus und plant neu. Dasselbe Verfahren läuft zum Vergleich mit
der echten Umgebung als Modell ("Orakel", die Obergrenze für diesen Planer)
und ohne Modell ("Zufall"). 20 Episoden, Abbruch nach 40 Schritten.

| Horizont | Weltmodell | Orakel | Zufall |
| --- | --- | --- | --- |
| 3 | 8/20, 25,0 Schritte | 15/20, 17,8 | 9/20, 33,1 |
| 6 | 20/20, 4,5 Schritte | 19/20, 11,3 | 9/20, 33,1 |
| 12 | 20/20, 4,5 Schritte | 20/20, 5,2 | 9/20, 33,1 |

Bei Horizont 6 ist der Träumer besser als die Wirklichkeit. Das ist kein
Kompliment, sondern der interessanteste Messwert des Projekts, siehe unten.

## Was beim Bauen wehgetan hat

Drei Dinge, die im ersten Anlauf schiefgingen.

**Der Autoencoder lernte die Karte und ignorierte den Agenten.** Erste
Fassung: Encoder 49 → 8 mit tanh, direkt auf den Rohpixeln. Der
Rekonstruktionsfehler fiel auf 0,0015 und blieb dort, was nach Konvergenz
aussieht. Tatsächlich war das exakt der Fehler, den man bekommt, wenn man die
Wände und das Ziel perfekt malt und den Agenten weglässt: ein Pixel von
neunundvierzig, im Mittel unsichtbar. Die Positionsquote lag bei 4 bis 8
Prozent, schlechter als das starre Vergleichsmodell mit 35 Prozent.

Die Ursache stand in den Latents:

```
latent  ['-1.00', '1.00', '-1.00', '-1.00', '1.00', '-1.00', '-1.00', '0.03']
```

Sieben von acht Zahlen kleben an ±1. In fast jedem Pixel steht immer derselbe
Wert, die Wände bewegen sich nie. Diese Konstanten treiben die gewichtete
Summe so weit ins Positive oder Negative, dass tanh sättigt, und dort ist die
Ableitung null. Es kam kein Gradient mehr zurück. Die Lösung ist eine Zeile:
das Durchschnittsbild abziehen, bevor der Encoder es sieht. Danach steht im
Bild nur noch das, was sich tatsächlich ändert. Positionsquote nach 16
Epochen: 100 Prozent.

**Der Rekonstruktionsfehler war die falsche Kennzahl.** Er wäre nie
aufgefallen, wenn ich nur auf die Verlustkurve geschaut hätte, denn 0,0015
sieht klein aus. Seitdem zählt das Training bei jeder Epoche mit, ob der
Agent in der Rekonstruktion auf dem richtigen Feld landet. Das sind zwölf
Zeilen und der einzige Grund, warum der Fehler überhaupt sichtbar wurde:

```
Epoche  5  Rekonstruktionsfehler 0.00146   Agent gefunden 38.3%
Epoche  6  Rekonstruktionsfehler 0.00076   Agent gefunden 85.3%
Epoche  7  Rekonstruktionsfehler 0.00022   Agent gefunden 100.0%
```

**Das Weltmodell schlägt das Orakel, weil es sich irrt.** Bei Horizont 6
erreicht der Träumer 20 von 20 Zielen in 4,5 Schritten, die echte Umgebung
19 von 20 in 11,3. Ein gelerntes Modell kann nicht besser sein als das
Original, also habe ich nachgesehen, woher der Vorsprung kommt.

Er kommt von den Feldern, die weiter als sechs Schritte vom Ziel entfernt
sind. Dort findet das Orakel in 100 gewürfelten Folgen keine einzige, die das
Ziel trifft: Alle Folgen bekommen den Wert 0, der Planer hat nichts zu
vergleichen und wählt praktisch zufällig. Das Weltmodell dagegen halluziniert
Belohnungen zwischen 0,00003 und 0,77, und zwar bevorzugt für Folgen, die in
die richtige Richtung laufen. Aus einer Belohnung, die nur auf einem einzigen
Feld existiert, wird ein Gefälle über den ganzen Raum.

Beide Hälften der Erklärung misst `python weltmodell.py warum` nach. Auf den
drei Feldern jenseits des Horizonts, 30 Wiederholungen, 90 Züge je Planer:

| Planer | Zug verkürzt den Weg zum Ziel |
| --- | --- |
| Weltmodell | 82,2 % |
| Orakel | 46,7 % |

Bei Horizont 12, wenn das Orakel die Belohnung selbst findet, holt es auf und
zieht mit 20 von 20 gleich. Der Vorsprung des Träumers war also geborgt: Seine
Ungenauigkeit wirkte wie ein geformtes Belohnungssignal. Das ist bequem und
gefährlich zugleich – dieselbe Unschärfe kann genauso gut Belohnungen dort
erfinden, wo keine sind. Bei Horizont 3 passiert genau das: 8 von 20, damit
schlechter als reiner Zufall mit 9 von 20.

## Was bewusst fehlt

Eine stochastische Umgebung (hier ist jeder Übergang deterministisch, ein
echtes Weltmodell müsste Wahrscheinlichkeiten ausgeben, wie das MDN-RNN bei
Ha & Schmidhuber), Rekurrenz für teilweise beobachtbare Welten (die
Beobachtung zeigt hier den gesamten Zustand, also reicht ein Netz ohne
Gedächtnis), ein VAE statt eines schlichten Autoencoders, eine gelernte
Politik statt Random Shooting, gezielte Exploration statt zufälligem Laufen,
und alles, was mit Bildgrößen jenseits von 49 Pixeln zu tun hat.

## Zum Nachlesen

- Ha & Schmidhuber (2018), *World Models*: [arxiv.org/abs/1803.10122](https://arxiv.org/abs/1803.10122)
- Hafner et al. (2020), *Dream to Control*: [arxiv.org/abs/1912.01603](https://arxiv.org/abs/1912.01603)
- Kingma & Ba (2014), *Adam*: [arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)
- Glorot & Bengio (2010), *Understanding the difficulty of training deep feedforward neural networks*: [proceedings.mlr.press/v9/glorot10a.html](https://proceedings.mlr.press/v9/glorot10a.html)
