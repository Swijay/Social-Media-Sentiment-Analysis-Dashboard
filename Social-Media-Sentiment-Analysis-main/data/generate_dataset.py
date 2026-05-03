"""
generate_dataset.py
--------------------
Generates a realistic synthetic social media dataset with
Positive, Negative, and Neutral sentiment labels.
Run this once to create data/social_media_posts.csv
"""

import pandas as pd
import random
import os

# ── reproducibility ──────────────────────────────────────────────────────────
random.seed(42)

# ── sample text pools ────────────────────────────────────────────────────────
POSITIVE_POSTS = [
    "I absolutely love this product! Best purchase I've ever made 😍",
    "Amazing customer service! They resolved my issue in minutes 🙌",
    "This app is incredibly smooth and fast. 10/10 would recommend!",
    "Just got my order and wow, the quality is outstanding! 🎉",
    "Netflix just dropped the best series of the year. Can't stop watching!",
    "Zomato delivery was super fast today. Food was piping hot ❤️",
    "Swiggy never disappoints. Great food, great packaging!",
    "Flipkart sale is amazing! Got my laptop at 40% discount 🔥",
    "Amazon Prime delivery in 1 day – this is next level service!",
    "The new update is brilliant. App performance improved massively.",
    "Feeling grateful for this brand. They truly care about customers.",
    "Ordered flowers for my mom and they arrived fresh and beautiful 🌸",
    "Best pizza I've ever had! The crust was perfectly crispy.",
    "This phone battery lasts all day. No complaints at all!",
    "The movie was absolutely phenomenal. Must watch for everyone!",
    "Great experience at the new restaurant downtown. Loved the ambiance.",
    "This skincare product literally transformed my skin in 2 weeks!",
    "Super happy with my purchase. Fast shipping and great quality.",
    "The team at the bank was so helpful and professional. 5 stars!",
    "My subscription is totally worth it. So many features for the price.",
    "Excellent food quality and great value for money!",
    "The app UI is so clean and intuitive. Love the redesign!",
    "Just finished their online course. Learned so much. Highly recommend!",
    "Customer support team went above and beyond. Truly impressive!",
    "This is the best investment I've made this year. Returns are solid.",
    "Really impressed with the packaging. Zero damage during transit.",
    "The hotel stay was perfect. Staff was warm and welcoming.",
    "Smooth checkout experience. No glitches at all. Great job dev team!",
    "I've been a loyal customer for 5 years and they never disappoint.",
    "Finally a food delivery app that actually delivers on time! 👏",
]

NEGATIVE_POSTS = [
    "Terrible experience! My order never arrived and support ghosted me 😡",
    "This app crashes every 5 minutes. Completely unusable!",
    "Worst customer service I've ever experienced. Total waste of time.",
    "Received a damaged product and got zero help from the company.",
    "Waiting 3 weeks for my order. This is absolutely unacceptable!",
    "The food was cold and the packaging was broken. Disgusting!",
    "I've been charged twice and no one is responding to my complaint.",
    "The quality is nothing like what was shown in the pictures. Scam!",
    "Account got hacked and support is taking days to respond. Shameful.",
    "App updated and now it doesn't work at all. Disaster of an update.",
    "The subscription fee went up by 50% with zero prior notice. Outrageous!",
    "Delivery was 2 hours late and the food was stale. Never ordering again.",
    "This product broke after 2 uses. Completely false advertising.",
    "The movie was a huge disappointment. Terrible writing and poor acting.",
    "Battery drains in 3 hours. This phone is overpriced garbage.",
    "Rude staff at the store. I was completely ignored for 20 minutes.",
    "Hidden charges everywhere. This company is extremely deceptive.",
    "The app deleted all my data after the update. I'm furious!",
    "Worst pizza ever. Cold, soggy, and arrived 90 minutes late.",
    "Misleading advertisement. The product looks nothing like the ad.",
    "Customer care put me on hold for 45 minutes and then disconnected.",
    "The hotel room was dirty and nothing like the photos on the website.",
    "App keeps logging me out randomly. Completely unacceptable behavior.",
    "This company clearly doesn't value their customers at all.",
    "My refund was supposed to arrive 2 weeks ago. Still nothing!",
    "Terrible quality control. Third defective item I've received.",
    "The service has become so bad lately. Lost a loyal customer today.",
    "Installation was a nightmare. Manual is completely confusing.",
    "EMI option not working properly. Transaction failed 3 times!",
    "This is daylight robbery. Paying premium price for budget quality.",
]

NEUTRAL_POSTS = [
    "Just placed my order on Flipkart. Will update once it arrives.",
    "Netflix released a new show today. Haven't watched it yet.",
    "The app got an update. Downloading it now.",
    "My delivery is out for dispatch. Tracking says tomorrow.",
    "Attended a product launch event today. It was informative.",
    "Ordered from Swiggy for the first time. Let's see how it goes.",
    "The new phone has a 5000mAh battery. Interesting spec sheet.",
    "Just signed up for the premium plan. Will review it next month.",
    "The annual sale starts tomorrow. Looking at a few products.",
    "Package arrived. Yet to open it. Will share review soon.",
    "Just read about the new feature update on their blog.",
    "Comparing prices between Amazon and Flipkart before buying.",
    "The stock market was flat today. Mixed signals overall.",
    "Filled the feedback form for the restaurant. Awaiting response.",
    "Watching the trailer of the new series. Looks interesting.",
    "My account has been under review for 2 days now.",
    "Just downloaded the app. Still exploring its features.",
    "Got an email about renewal. Will decide by end of the week.",
    "The delivery partner called to confirm my address. Expected tonight.",
    "They announced a new product line. Have to check the pricing.",
    "Service was average. Not great, not terrible.",
    "The product is okay for the price. Nothing extraordinary.",
    "Attended the webinar. It covered the basics well.",
    "Received an OTP for login. Seems like a standard security check.",
    "The menu has changed a bit. Some old items have been removed.",
    "Just read the terms and conditions for the new plan.",
    "The interface looks different after the update. Getting used to it.",
    "Support responded. Waiting for the actual resolution.",
    "Food was decent. Not the best I've had but not bad either.",
    "The app shows my order as 'processing'. Will check again later.",
]

PLATFORMS = ["Twitter", "Instagram", "Facebook", "Reddit", "YouTube", "LinkedIn"]
BRANDS    = ["Amazon", "Flipkart", "Zomato", "Swiggy", "Netflix", "Apple",
             "Samsung", "HDFC Bank", "Paytm", "Myntra", "Ola", "Uber",
             "Airbnb", "Google", "Microsoft"]

def build_dataset(n: int = 900) -> pd.DataFrame:
    """Create a balanced synthetic dataset with n total rows."""
    rows = []
    per_class = n // 3

    pools = [
        (POSITIVE_POSTS, "Positive"),
        (NEGATIVE_POSTS, "Negative"),
        (NEUTRAL_POSTS,  "Neutral"),
    ]

    post_id = 1
    for pool, label in pools:
        for _ in range(per_class):
            text = random.choice(pool)
            rows.append({
                "post_id":   post_id,
                "platform":  random.choice(PLATFORMS),
                "brand":     random.choice(BRANDS),
                "text":      text,
                "sentiment": label,
                "likes":     random.randint(0, 5000),
                "shares":    random.randint(0, 1000),
                "date":      pd.Timestamp("2024-01-01") + pd.Timedelta(days=random.randint(0, 364)),
            })
            post_id += 1

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "social_media_posts.csv")
    df = build_dataset(n=900)
    df.to_csv(out_path, index=False)
    print(f"[OK]  Dataset saved -> {out_path}")
    print(f"      Shape  : {df.shape}")
    print(f"      Labels : {df['sentiment'].value_counts().to_dict()}")
    print("      Sample post IDs:", df['post_id'].head(3).tolist())
