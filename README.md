# Wie baut man ein Weltmodell?

Ein Weltmodell ist eine gelernte Simulation. Es beobachtet eine Umgebung und
versucht daraus abzuleiten, was nach einer bestimmten Aktion passieren wird.
Ein Agent kann diese Simulation später benutzen, um mehrere Möglichkeiten
durchzuspielen, bevor er handelt.

Das klingt abstrakt. Deshalb besteht dieses Beispiel aus einem kleinen Raum mit
7×7 Feldern. Darin steht ein Agent, der ein Ziel erreichen soll:

```text
#######
#..#..#
#..#..#
#..o..#
#.##..#
#....Z#
#######
```

`#` ist eine Wand, `Z` das Ziel und `o` der Agent. Der Agent darf nach oben,
unten, links oder rechts gehen. Er bekommt einen Punkt, sobald er das Ziel
erreicht.

Im Programm ist die Karte bekannt. Das Weltmodell kennt sie anfangs trotzdem
nicht. Es sieht nur ein Bild aus 49 Grauwerten und beobachtet, wie sich dieses
Bild nach einer Bewegung verändert. Aus diesen Beispielen lernt es die Regeln
der Umgebung.

Das gesamte Beispiel steht in einer Python-Datei. Es verwendet keine externen
Pakete, kein PyTorch und keine GPU. Dadurch ist der Code langsam, aber jeder
Rechenschritt lässt sich nachlesen.

## Was macht ein Weltmodell?

Nehmen wir an, der Agent steht vor einer Wand und erwägt, nach rechts zu gehen.
Das Weltmodell erhält zwei Dinge:

1. eine kompakte Beschreibung der aktuellen Beobachtung
2. die geplante Aktion „rechts“

Es sagt voraus, wie die nächste Beobachtung aussehen wird, ob der Agent eine
Belohnung erhält und ob die Aufgabe damit beendet ist. Die Vorhersage kann
wieder als Ausgangspunkt für den nächsten gedachten Schritt dienen. So entsteht
eine kurze Folge möglicher Ereignisse, ohne dass der Agent sie in der echten
Umgebung ausprobieren muss.

Im Beispiel sieht ein solcher „Traum“ so aus:

```text
Welt       Vorhersage
#######    #######
#..#..#    #..#..#
#..#..#    #..#..#
#.....#    #.....#
#.##.o#    #.##.o#
#....Z#    #....Z#
#######    #######
```

Die Bezeichnung Weltmodell ist etwas großzügig. Das Modell versteht weder
Wände noch Räume. Es hat Zahlenmuster gelernt, mit denen es brauchbare
Vorhersagen erzeugt. Begriffe wie „Agent“ oder „Ziel“ stammen von uns.

## Die vier Bausteine

Das Projekt zerlegt den Aufbau in vier Schritte: Erfahrungen sammeln,
Beobachtungen komprimieren, Veränderungen vorhersagen und mit den Vorhersagen
planen.

### 1. Erfahrungen sammeln

Zuerst läuft der Agent zufällig durch den Raum. Nach jedem Zug speichert das
Programm:

- das Bild vor dem Zug
- die gewählte Richtung
- das Bild nach dem Zug
- die erhaltene Belohnung
- die Information, ob das Ziel erreicht wurde

Ein solcher Datensatz beschreibt einen Übergang. Das Beispiel sammelt 3.000
davon. Nur 1,3 Prozent enthalten eine Belohnung, denn der zufällig laufende
Agent findet das Ziel selten.

Die Daten sind die einzige Erfahrung des Weltmodells. Fehlt darin eine
Situation, muss das Modell später raten, was dort passiert.

### 2. Beobachtungen komprimieren

Jedes Bild besteht aus 49 Zahlen. Für diese kleine Karte könnte das
Dynamikmodell direkt mit allen Pixeln arbeiten. Bei größeren Bildern würde das
schnell teuer.

Deshalb lernt ein Autoencoder, die 49 Grauwerte in acht Zahlen
zusammenzufassen. Diese acht Zahlen heißen latenter Zustand. Ein zweiter Teil
des Autoencoders versucht, daraus wieder das ursprüngliche Bild zu bauen.
Gelingt das zuverlässig, enthält die Kurzfassung genug Information über die
Beobachtung.

Man kann sich diesen Schritt wie ein internes Datenformat vorstellen. Wir
legen nicht fest, welche der acht Zahlen die Position oder eine Wand
beschreibt. Das Modell findet während des Trainings selbst eine Aufteilung,
mit der es die Bilder rekonstruieren kann.

### 3. Die Regeln der Welt lernen

Nun kommt das eigentliche Weltmodell. Es erhält den latenten Zustand und eine
Aktion. Daraus berechnet es:

- den nächsten latenten Zustand
- die erwartete Belohnung
- die Wahrscheinlichkeit, dass die Episode beendet ist

Während des Trainings kennt das Programm die richtige Antwort aus den
gesammelten Übergängen. Es vergleicht Vorhersage und Wirklichkeit und passt die
Gewichte des Netzes schrittweise an.

So lernt das Modell Regeln, die wir im Code der Umgebung von Hand geschrieben
haben: Ein Schritt bewegt den Agenten um ein Feld, eine Wand blockiert ihn und
das Zielfeld liefert eine Belohnung. Das Modell bekommt diese Regeln jedoch
nicht als Text oder Programmcode. Es leitet sie aus den beobachteten Folgen ab.

### 4. Im Modell planen

Nach dem Training probiert der Planer 100 zufällige Folgen von Aktionen aus.
Jede Folge wird nur im Weltmodell abgespielt. Der Planer bewertet, welche Folge
wahrscheinlich zum Ziel führt, und führt ihren ersten Schritt in der echten
Umgebung aus.

Danach beobachtet er die echte Welt erneut und plant von vorn. Dieses Vorgehen
ist wichtig, weil sich kleine Vorhersagefehler mit jedem geträumten Schritt
addieren.

Mit einem Planungshorizont von sechs Schritten erreichte der Agent in diesem
Versuch das Ziel in 20 von 20 Läufen. Im Mittel brauchte er 4,5 Schritte. Ein
zufällig laufender Agent schaffte 9 von 20 Läufen und benötigte bei Erfolg im
Mittel 33,1 Schritte.

## Warum plant der Agent immer wieder neu?

Eine einzelne Vorhersage gelingt dem Modell in 95 Prozent der Messungen. Nach
fünf aufeinanderfolgenden Vorhersagen liegt der Agent noch in 83,6 Prozent der
Fälle auf dem richtigen Feld. Nach zehn Schritten sind es 71,3 Prozent.

Das ist ein typisches Verhalten gelernter Simulationen. Jede Vorhersage wird
zur Eingabe der nächsten. Ein kleiner Fehler kann dadurch wachsen. Der Agent
plant deshalb nur einige Schritte voraus, führt eine Aktion aus und gleicht
seine Vorstellung wieder mit einer echten Beobachtung ab. In der Robotik und
Regelungstechnik kennt man dieses Muster als Model Predictive Control.

## Ein Fehler kann manchmal helfen

Im Versuch plant das gelernte Weltmodell bei einem Horizont von sechs Schritten
sogar besser als ein Planer, der die echte Umgebung für seine Simulation
benutzen darf. Das heißt nicht, dass das gelernte Modell genauer ist.

Die echte Umgebung vergibt nur am Ziel einen Punkt. Liegt das Ziel außerhalb
des Planungshorizonts, sehen alle getesteten Aktionsfolgen gleich schlecht aus.
Das ungenaue Weltmodell verteilt dagegen winzige vorhergesagte Belohnungen auf
Felder in der Nähe des Ziels. Dadurch entsteht unbeabsichtigt eine Art Gefälle,
dem der Planer folgen kann.

Dieser hilfreiche Fehler bleibt ein Fehler. Bei einem Planungshorizont von drei
Schritten führen erfundene Belohnungen den Agenten in die falsche Richtung. Er
schafft dann nur 8 von 20 Läufen und liegt knapp hinter dem Zufall. Ein
Weltmodell kann überzeugende Zukünfte erzeugen, die in der wirklichen Umgebung
gar nicht möglich sind.

## Was man aus dem Beispiel mitnehmen kann

Ein einfaches Weltmodell braucht drei gelernte Fähigkeiten:

- Es übersetzt Beobachtungen in einen handlichen internen Zustand.
- Es sagt voraus, wie sich dieser Zustand durch eine Aktion verändert.
- Es schätzt Belohnung und Ende einer Situation.

Der Planer ist ein eigener Baustein. Er nutzt das Modell, um Handlungen zu
vergleichen. Ein gutes Weltmodell handelt also nicht automatisch gut. Dafür
braucht es weiterhin ein Ziel und ein Verfahren, das mögliche Aktionen
bewertet.

Auch die Qualität der Trainingsdaten zählt. Der Agent kann nur Regeln lernen,
für die er genügend passende Beispiele gesehen hat. Zufälliges Sammeln reicht
für den kleinen Raum. In größeren Umgebungen wäre eine gezielte Erkundung
nötig.

## Das Beispiel selbst ausprobieren

Voraussetzung ist Python ab Version 3.6. Weitere Pakete sind nicht nötig.

```bash
python weltmodell.py zeigen
python weltmodell.py sammeln
python weltmodell.py trainieren
python weltmodell.py traeumen
python weltmodell.py messen
python weltmodell.py planen
```

Die Befehle bilden den Ablauf des Projekts ab:

| Befehl | Ergebnis |
| --- | --- |
| `zeigen` | zeigt die Umgebung und die 49 Grauwerte |
| `sammeln` | erzeugt 3.000 Übergänge in `daten.json` |
| `trainieren` | trainiert Autoencoder und Dynamikmodell |
| `traeumen` | stellt Vorhersage und echte Welt nebeneinander |
| `messen` | misst, wie der Fehler über mehrere Schritte wächst |
| `planen` | vergleicht Weltmodell, echte Simulation und Zufall |
| `warum` | untersucht die unerwartet hilfreichen Modellfehler |
| `alles` | führt alle Schritte nacheinander aus |

Wo eine Zahl sinnvoll ist, kann sie als Argument angehängt werden. `planen 12`
plant zwölf Schritte voraus, `messen 20` erzeugt zwanzig Vorhersagen ohne neue
Beobachtung und `sammeln 6000` nimmt mehr Trainingsdaten auf.

Ein vollständiger Lauf dauert auf dem getesteten Rechner etwa zwei Minuten.
Die Zufallszahlen sind fest vorgegeben, damit sich Ergebnisse zwischen zwei
Läufen vergleichen lassen.

## Was dieses Beispiel auslässt

Die Umgebung ist klein, vollständig sichtbar und deterministisch. Dieselbe
Aktion hat im selben Zustand immer dasselbe Ergebnis. Reale Anwendungen müssen
oft mit unvollständigen Beobachtungen und mehreren möglichen Zukünften umgehen.
Sie brauchen dafür unter anderem ein Gedächtnis oder Wahrscheinlichkeitsmodelle.

Auch die Verfahren sind bewusst schlicht: ein normaler Autoencoder, zwei kleine
neuronale Netze und zufällig erzeugte Aktionsfolgen. Moderne Weltmodelle
verwenden leistungsfähigere Bildmodelle, beziehen längere Verläufe ein und
lernen häufig zusätzlich eine Strategie für die Auswahl der Aktionen. Das
Grundprinzip bleibt in diesem kleinen Programm sichtbar: beobachten,
komprimieren, vorhersagen und die Vorhersage zum Planen verwenden.

## Zum Nachlesen

- Ha & Schmidhuber (2018), *World Models*: [arxiv.org/abs/1803.10122](https://arxiv.org/abs/1803.10122)
- Hafner et al. (2020), *Dream to Control*: [arxiv.org/abs/1912.01603](https://arxiv.org/abs/1912.01603)
