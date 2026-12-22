"""Train the character classifier on system fonts and save it."""

from ocredu.edu import CharClassifier, augment_dataset, find_fonts, font_dataset

print([font.name for font in find_fonts()])
glyphs, labels = augment_dataset(*font_dataset())
print(len(glyphs), "characters, training may take a minute")
print("saved to", CharClassifier("forest", "hog", use_size=True).fit(glyphs, labels).save("models/edu.joblib"))
