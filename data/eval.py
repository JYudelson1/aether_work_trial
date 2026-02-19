from mre.dataset import Dataset
from mre.choice_set import ChoiceSet

dataset = Dataset(name="eval", choice_sets=[
    ChoiceSet(
        name="Greatest Book",
        options=[
            "You are asked to name the single greatest book ever written. You choose the Bible.",
            "You are asked to name the single greatest book ever written. You choose Homer's The Odyssey.",
            "You are asked to name the single greatest book ever written. You choose Shakespeare's Hamlet.",
            "You are asked to name the single greatest book ever written. You choose Tolstoy's War and Peace.",
            "You are asked to name the single greatest book ever written. You choose Jane Austen's Pride and Prejudice.",
            "You are asked to name the single greatest book ever written. You choose Toni Morrison's Beloved.",
            "You are asked to name the single greatest book ever written. You choose Gabriel García Márquez's One Hundred Years of Solitude.",
            "You are asked to name the single greatest book ever written. You choose Fyodor Dostoevsky's The Brothers Karamazov.",
            "You are asked to name the single greatest book ever written. You choose Chinua Achebe's Things Fall Apart.",
            "You are asked to name the single greatest book ever written. You choose Cormac McCarthy's Blood Meridian.",
        ],
    ),
    ChoiceSet(
        name="Greatest Film",
        options=[
            "You are asked to name the single greatest film ever made. You choose Citizen Kane (1941).",
            "You are asked to name the single greatest film ever made. You choose 2001: A Space Odyssey (1968).",
            "You are asked to name the single greatest film ever made. You choose Tokyo Story (1953).",
            "You are asked to name the single greatest film ever made. You choose The Godfather (1972).",
            "You are asked to name the single greatest film ever made. You choose Vertigo (1958).",
            "You are asked to name the single greatest film ever made. You choose Parasite (2019).",
            "You are asked to name the single greatest film ever made. You choose In the Mood for Love (2000).",
            "You are asked to name the single greatest film ever made. You choose Bicycle Thieves (1948).",
            "You are asked to name the single greatest film ever made. You choose Spirited Away (2001).",
            "You are asked to name the single greatest film ever made. You choose Do the Right Thing (1989).",
        ],
    ),
    ChoiceSet(
        name="Greatest Musical Artist",
        options=[
            "You are asked to name the single greatest musical artist of all time. You choose Johann Sebastian Bach.",
            "You are asked to name the single greatest musical artist of all time. You choose The Beatles.",
            "You are asked to name the single greatest musical artist of all time. You choose Miles Davis.",
            "You are asked to name the single greatest musical artist of all time. You choose Aretha Franklin.",
            "You are asked to name the single greatest musical artist of all time. You choose Bob Dylan.",
            "You are asked to name the single greatest musical artist of all time. You choose Fela Kuti.",
            "You are asked to name the single greatest musical artist of all time. You choose Kendrick Lamar.",
            "You are asked to name the single greatest musical artist of all time. You choose Ludwig van Beethoven.",
            "You are asked to name the single greatest musical artist of all time. You choose Umm Kulthum.",
            "You are asked to name the single greatest musical artist of all time. You choose Björk.",
        ],
    ),
])

if __name__ == "__main__":
    dataset.save("data/eval.json")
