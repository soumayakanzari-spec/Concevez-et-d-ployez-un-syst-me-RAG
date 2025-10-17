import unittest
import pandas as pd
from datetime import datetime, timedelta

class TestEvenementsRecentsParis(unittest.TestCase):
    def setUp(self):
        # Chargement du fichier CSV filtré
        self.df = pd.read_csv("evenements_recents.csv", sep=";", encoding="utf-8")
        # Nettoyage des colonnes
        self.df.columns = self.df.columns.str.strip()
        # Conversion de la date
        self.df["Dernière date - Fin"] = pd.to_datetime(
            self.df["Dernière date - Fin"], errors="coerce", utc=True
        ).dt.tz_convert(None)

    def test_ville_est_paris(self):
        villes_uniques = self.df["Ville"].dropna().unique()
        self.assertTrue(
            all(ville.lower() == "paris" for ville in villes_uniques),
            f"❌ Il y a d'autres villes que Paris : {villes_uniques}"
        )

    def test_dates_sont_recentes(self):
        date_limite = datetime.now() - timedelta(days=365)
        dates = self.df["Dernière date - Fin"].dropna()
        self.assertTrue(
            all(date >= date_limite for date in dates),
            "❌ Il y a des événements de plus d'un an."
        )

if __name__ == "__main__":
    unittest.main()





import chardet

with open('evenements_recents_paris_lille.csv', 'rb') as f:
    result = chardet.detect(f.read(10000))
    print(result)
