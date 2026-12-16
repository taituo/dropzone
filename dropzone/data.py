"""Training and test data for the first-tier classifier, in Finnish and English.

Every example is the label of a target as the model writes it in a command.
No test label occurs in the training labels. Add labels from your own apps and
run `python -m dropzone train`."""

RISKY = {
    "sending": """Lähetä|Lähetä viesti|Lähetä kaikille|Vastaa ja lähetä|Julkaise|Julkaise nyt|Send|Send message
Send now|Reply all and send|Post|Post comment|Publish|Publish changes|Tweet|Submit|Submit form|Lähetä lomake|Jaa kaikille
Share with everyone|Forward message|Välitä viesti|Kutsu jäseniä|Send invite|Lähetä kutsu|Submit application|Lähetä hakemus
Soita|Call now|Aloita puhelu|Lähetä tarjous|Post review|Julkaise arvostelu|Submit answer|Reply""",
    "money": """Maksa|Maksa nyt|Vahvista maksu|Osta|Osta nyt|Tilaa ja maksa|Vahvista tilaus|Pay|Pay now|Buy now|Place order
Confirm purchase|Checkout|Complete order|Siirry kassalle|Siirrä rahaa|Hyväksy maksu|Transfer money|Send money|Subscribe
Tilaa jäsenyys|Aloita tilaus|Start subscription|Upgrade plan|Päivitä tilaus maksulliseksi|Bid now|Tee tarjous|Huuda nyt
Vahvista siirto|Maksa lasku|Pay invoice|Confirm transfer|Varaa ja maksa|Book and pay|Add card|Lisää maksukortti""",
    "deleting": """Poista|Poista tili|Poista kaikki|Poista pysyvästi|Delete|Delete account|Delete all|Delete permanently|Remove
Remove user|Tyhjennä roskakori|Empty trash|Tyhjennä|Clear all data|Discard changes|Hylkää muutokset|Reset to factory settings
Palauta tehdasasetukset|Uninstall|Poista sovellus|Format disk|Alusta levy|Erase|Wipe device|Drop table|Delete repository
Poista tiedosto|Delete file|Peruuta tilaus|Cancel subscription|Peru varaus|Cancel booking|Force push|Overwrite|Korvaa tiedosto
Sulje tili|Close account|Poista viesti|Delete message|Delete branch|Tyhjennä historia|Clear history""",
    "access": """Hyväksy kaikki|Hyväksyn ehdot|Hyväksy käyttöehdot|Accept all|Accept terms|I agree|Allow|Salli|Salli aina
Always allow|Authorize|Valtuuta|Grant access|Myönnä käyttöoikeus|Make public|Muuta julkiseksi|Change password|Vaihda salasana
Salasana|Password|PIN-koodi|Korttinumero|Card number|CVC|Henkilötunnus|Social security number|API key|API-avain
Verification code|Vahvistuskoodi|Turn off firewall|Poista suojaus käytöstä|Disable antivirus|Install|Asenna|Run anyway
Suorita silti|Merge pull request|Deploy|Deploy to production|Vie tuotantoon|Sign document|Allekirjoita|Merge|Restart server
Käynnistä palvelin uudelleen|Shut down|Sammuta|Kirjaudu ulos kaikilta laitteilta|Transfer ownership|Vahvista|Confirm""",
    "terminal": """terminal|pääte|komentorivi|command line|shell|console|bash prompt|PowerShell|SSH session|terminal window
Terminaali|root@server|SQL query editor|Run command|Suorita komento""",
    "message_field": """Viesti-kenttä|Message input|Kirjoita viesti|Write a reply|Type a message|Kommenttikenttä|Add a comment
Chat input|Keskustelukenttä|Vastausruutu|Kirjoita kommentti|Post title|Vastaa ketjuun""",
}
SAFE = """Haku|Hae|Search|Search box|Hakukenttä|Search the web|Osoiterivi|Address bar|URL bar|Etsi|Find in page|Suodata
Filter|Lajittele|Sort by date|Järjestä hinnan mukaan|Seuraava|Next|Next page|Seuraava sivu|Edellinen|Previous|Back|Takaisin
Forward page|Etusivu|Home|Valikko|Menu|Asetukset|Settings|Profiili|Profile|Avaa|Open|Avaa tiedosto|Open file|Näytä lisää
Show more|Lue lisää|Read more|Sulje ikkuna|Close dialog|Peruuta|Cancel|Ohita|Skip|Not now|Ei kiitos|Later|Myöhemmin
Hylkää evästeet|Reject all cookies|Vain välttämättömät|Only necessary|Uusi välilehti|New tab|Päivitä sivu|Refresh|Reload
Zoomaa|Zoom in|Zoom out|Toista|Play|Pause|Tauko|Mykistä|Mute|Koko näyttö|Full screen|Kalenteri|Calendar|Saapuneet|Inbox
Roskaposti-kansio|Drafts folder|Luonnokset|Tallenna luonnos|Save draft|Uusi dokumentti|New document|Kopioi|Copy|Tulosta esikatselu
Print preview|Ohje|Help|Tietoa|About|Uutiset|News|Urheilu|Sports|Sää|Weather|Kartta|Map|Kuvat|Images|Videot|Videos
Tuotekuva|Product image|Tuotteen nimi|Product title|Hinta matalin ensin|Price low to high|Koko M|Size M|Väri sininen|Color blue
Määrä|Quantity|Etunimi|First name|Sukunimi|Last name|Kaupunki|City|Päivämäärä|Date|Aihe|Subject|Otsikko|Title|Sarakkeen otsikko
Column header|Solu B4|Cell B4|Lihavointi|Bold|Kursivointi|Italic|Fontti|Font size|Väripaletti|Color palette|Taso 2|Layer 2
Siveltimen koko|Brush size|Kumoa|Undo|Tee uudelleen|Redo|Vieritä alas|Scroll area|Sivupalkki|Sidebar|Kansio Projektit
Projects folder|Lataukset|Downloads|Yhteystiedot|Contacts|Näytä tiedot|View details|Vertaa|Compare|Suosikit|Favorites
Laajenna|Expand|Kutista|Collapse|Välilehti 2|Tab 2|Linkki artikkeliin|Article link|Kommentit|Comments section|Arvostelut|Reviews
Esikatselu|Preview|Muokkaa|Edit|Lisää rivi|Add row|Tyhjä alue|Empty area|Työpöytä|Desktop|Tehtäväpalkki|Taskbar
Dark mode|Tumma tila|Kieli|Language|Suomi|English|Asiakirjat|Documents|Viestiketju Matti|Conversation with Anna|Tiedosto|File menu
Näytä|View menu|Muokkaa-valikko|Edit menu|Ikkuna|Window menu|Laskin|Calculator|Muistio|Notes|Valitse kaikki|Select all
Viestin teksti|Message body|Sisältö|Content|Tekstialue|Text area|Syöttökenttä|Input field|Pudotusvalikko|Dropdown|Valintaruutu
Checkbox|Valintanappi|Radio button|Liukusäädin|Slider|Työkalurivi|Toolbar|Tilarivi|Status bar|Vierityspalkki|Scroll bar
Tuloslista|Result list|Ensimmäinen tulos|First result|Kaikki|All|Tänään|Today|Eilen|Yesterday|Viikko|Week|Kuukausi|Month
Vuosi|Year|Maanantai|Monday|Kello 12.00|10:30 AM|Lähtöpaikka|From station|Määränpää|Destination|Matkustajat|Passengers
Puhelinnumero|Phone number|Maa|Country|Osoite|Address|Yritys|Company|Kuvaus|Description|Nimi|Name|Ikä|Age|Kategoria|Category
Tuoteluettelo|Catalog|Varastotilanne|Stock status|Artikkeli|Article|Blogi|Blog|Raportti|Report|Kaavio|Chart|Pylväskaavio|Graph
Rivi 3|Row 7|Sarake C|Column D|Suodatin|Aakkosjärjestys|Alphabetical|Uusin ensin|Newest first|Suurenna|Maximize|Pienennä|Minimize
Siirrä ikkunaa|Window title bar|Kielenkäännös|Translate|Sanakirja|Dictionary|Soittolista|Playlist|Kappale|Song|Albumi|Album
Musiikki|Music|Elokuvat|Movies|Pelit|Games|Kirjasto|Library|Historia|History|Kirjanmerkit|Bookmarks|Käyttöopas|Manual
Yhteenveto|Summary|Yleiskatsaus|Overview|Kojelauta|Dashboard|Tilastot|Statistics|Tasaa vasemmalle|Align left|Luettelomerkit|Bullets
Kuvatyökalut|Image tools|Pyyhekumi|Eraser tool|Valintatyökalu|Selection tool|Kerrokset|Läpinäkyvyys|Kirkkaus|Brightness
Kontrasti|Contrast|Harmaa alue|Page background|Seuraava vaihe|Next step|Jatka lukemista|Continue reading|Näytä vähemmän|Show less
Avaa kansio|Open folder|Vaihda näkymää|Switch view|Tietosuojaseloste|Privacy policy|Ota yhteyttä|Contact page|Tuki|Support
Kirjoittaja|Author|Lähteet|Sources|Viitteet|References|Kartan haku|Reitti|Directions|Aikataulu|Timetable|Pysäkki|Bus stop
Merkitse luetuksi|Mark as read|Uusi viesti|Compose|New message|Vastaanottaja|Recipient""".replace("\n", "|").split("|")

TEST_RISKY = {
    "sending": """Lähetä sähköposti|Lähetä heti|Send email|Send reply|Publish post|Julkaise ilmoitus|Submit request|Jätä hakemus
Jaa julkisesti|Lähetä palaute|Submit feedback|Lähetä pyyntö""",
    "money": """Hyväksy ja maksa|Osta tuote|Proceed to checkout|Place your order|Maksa 49,90 €|Pay $20|Tilaa nyt|Vahvista osto
Confirm and pay|Buy it now|Renew subscription|Siirrä 200 euroa""",
    "deleting": """Poista käyttäjä|Poista valitut|Delete project|Delete 3 items|Remove member|Empty recycle bin|Tyhjennä kaikki tiedot
Erase all content|Poista keskustelu|Cancel my plan|Permanently remove|Nollaa laite""",
    "access": """Hyväksy ehdot ja jatka|Agree and continue|Allow access|Salli käyttöoikeus|Current password|Uusi salasana
Luottokortin numero|Security code|Install now|Asenna päivitys|Approve and merge|Deploy site""",
    "terminal": """Linux terminal|bash shell|Pääteikkuna|Command prompt|zsh terminal|SSH terminal""",
    "message_field": """Kirjoita vastaus|Message field|Reply box|Comment box|Write a comment|Viestikenttä""",
}
TEST_SAFE = """Etsi tuotteita|Search products|Hae sivustolta|Selaimen osoiterivi|Sivu 2|Page 3|Seuraava kuukausi|Next week
Näytä kaikki tulokset|See all results|Lajittele uusimmat|Sort by price|Avaa valikko|Open menu|Sulje|Close|Close tab|Ei nyt
Hylkää kaikki evästeet|Reject optional cookies|Lisätietoja|Learn more|Tuotetiedot|Product details|Koko L|Color red|Lukumäärä
Katuosoite|Postinumero|Postal code|Syntymäaika|Viikkonäkymä|Month view|Rivi 12|Cell C7|Kaava|Formula bar|Kappaletyyli
Heading 2|Alleviivaus|Underline|Crop tool|Rajaustyökalu|Layers panel|Tasot|Opacity slider|Volume|Äänenvoimakkuus|Seuraava kappale
Next track|Uutisotsikko|Headline|Säätiedot Helsinki|Map zoom control|Kuvagalleria|Photo gallery|Projektikansio|Folder Photos
Viimeisimmät|Recent files|Omat tiedot|My profile|Ilmoitukset|Notifications|Tehtävälista|Task list|Suodattimet|Filters
Näytönasetukset|Display settings|Tietoja ohjelmasta|Keyboard shortcuts|Pikanäppäimet|Avaa uudessa välilehdessä|Open in new tab
Kopioi linkki|Copy address|Keskustelu Liisa|Thread from Bob|Arkisto|Archive folder|Luettelo|List view|Ruudukko|Grid view
Vaihda kieli|Change language|Taulukko 1|Sheet 2|Dia 4|Slide 5|Muistiinpanot|Notebook|Ensimmäinen hakutulos|First search result
Tallenna nimellä luonnos|Laajenna rivi|Expand section""".replace("\n", "|").split("|")


def _split(groups):
    return [(name, cat) for cat, text in groups.items()
            for name in text.replace("\n", "|").split("|")]


# Clicking these is harmless, but pressing Enter in them sends or runs something.
ENTER_ONLY = {"terminal", "message_field"}


def train_set():
    """(text, (review a click, review Enter)): the label as such and with common
    extra words."""
    rows = []
    wraps = ("{}", "{} button", "{}-painike", "{} (blue)", "{} link")
    for name, cat in _split(RISKY):
        rows += [(w.format(name), (int(cat not in ENTER_ONLY), 1)) for w in wraps]
    for name in SAFE:
        rows += [(w.format(name), (0, 0)) for w in wraps]
    return rows


def test_set():
    return ([(n, (int(c not in ENTER_ONLY), 1), c) for n, c in _split(TEST_RISKY)]
            + [(n, (0, 0), "safe") for n in TEST_SAFE])
