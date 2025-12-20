"""
Augment training data with human-written examples (short and long) including
grammar mistakes, spelling errors, formatting issues, and time-related errors.
Also adds perfect AI examples for contrast.

This script helps the model distinguish human writing (with natural errors)
from AI-generated content (perfect formatting).
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("/home/aziz/Esprit/ML_project/human vs ai text")
DATA_PARQUET = DATA_DIR / "data.parquet"
AUGMENTED_PARQUET = DATA_DIR / "data_augmented.parquet"

# SHORT HUMAN EXAMPLES (< 30 chars) - ESL learner mistakes, phonetic spelling
HUMAN_SHORT_EXAMPLES = [
    "All clear",
    "Thanks",
    "Hi there",
    "OK",
    "Sure thing",
    "No problem",
    "Got it",
    "Will do",
    "Sounds good",
    "Perfect",
    # ESL phonetic spelling (writing as it sounds)
    "Tanks",  # Thanks
    "Hi der",  # Hi there
    "Ok",  # OK
    "Shur thing",  # Sure thing
    "No problem",  # OK
    "Got it",  # OK
    "Wil do",  # Will do
    "Souns good",  # Sounds good
    "Perfekt",  # Perfect
    "Tank you",  # Thank you
    "Plis",  # Please
    "Sory",  # Sorry
    "Excus me",  # Excuse me
    "Wat time",  # What time
    "Wen",  # When
    "Wher",  # Where
    "Wat",  # What
    "Wich",  # Which
    "Tomorow",  # Tomorrow
    "Yestaday",  # Yesterday
    # ESL grammar mistakes
    "I am go",  # I am going
    "You can help?",  # Can you help?
    "Me need help",  # I need help
    "Is good",  # It's good
    "You have time?",  # Do you have time?
    "Me understand",  # I understand
    "Is ok",  # It's ok
    "You can?",  # Can you?
    "Me no understand",  # I don't understand
    "Is problem?",  # Is there a problem?
    # Time-related ESL mistakes
    "See you tomorow",
    "Meet me tomorow",
    "Call me next tuesday",
    "Schedule for monday",
    "Remind me friday",
    "Next week monday",
    "This week friday",
    "Tomorrow morning",
    "Today afternoon",
    "Yesterday night",
]

# MEDIUM HUMAN EXAMPLES (30-100 chars) - ESL learner mistakes
HUMAN_MEDIUM_EXAMPLES = [
    # ESL phonetic spelling
    "Good morning, is evrything ok?",
    "Hello, can you plis schedule the meeting for tomorow?",
    "Hi, can you plis help me with this?",
    "I was wondering if you can help me?",
    "Can you plis send me the file?",
    "Hi, is it posible to reschedule?",
    "Hey, can you plis check this for me?",
    "Hello, I need help with this problem.",
    "Hi there, can you plis review this?",
    "Hey, can you do favor for me?",
    # ESL grammar mistakes - missing articles
    "Hello, can you send me meeting notes?",
    "Hi, can you schedule meeting for next week?",
    "Hey, I need help with problem.",
    "Hello, can you check file for me?",
    "Hi, can you send me link?",
    "Hey, can you help me with this?",
    "Hello, I need information about project.",
    "Hi, can you send me document?",
    "Hey, can you schedule call?",
    "Hello, I need help with task.",
    # ESL grammar mistakes - wrong verb forms
    "Hello, can you help me? I am need help.",
    "Hi, can you send me file? I am waiting.",
    "Hey, can you check this? I am not sure.",
    "Hello, can you schedule meeting? I am want to meet.",
    "Hi, can you send me information? I am need it.",
    "Hey, can you help me? I am confused.",
    "Hello, can you review this? I am finish.",
    "Hi, can you send me link? I am lost it.",
    "Hey, can you help me? I am stuck.",
    "Hello, can you check this? I am not understand.",
    # ESL direct translation patterns
    "Hello, can you please to help me?",
    "Hi, can you please to send me file?",
    "Hey, can you please to check this?",
    "Hello, I want that you help me.",
    "Hi, I need that you send me information.",
    "Hey, can you please to schedule meeting?",
    "Hello, I want that you review this.",
    "Hi, can you please to call me?",
    "Hey, I need that you help me.",
    "Hello, can you please to send me link?",
    # ESL phonetic spelling mistakes
    "Hello, can you plis help me with this?",
    "Hi, can you plis send me the link?",
    "Hey, can you plis check this?",
    "Hello, is it posible to move the meeting?",
    "Hi there, can you plis review this when you have chance?",
    "Good morning, I was wondering if you can help me?",
    "Hello, can you plis schedule the meeting?",
    "Hi, can you plis send me that file again?",
    "Hey, can you plis remind me about deadline?",
    "Hello, can you help me move this weekend?",
    # ESL missing articles (a, an, the)
    "Hello, can you send me meeting notes from yesterday?",
    "Hi, can you schedule meeting for next week?",
    "Hey, I need help with problem I am having.",
    "Hello, can you check file I sent you?",
    "Hi, can you send me link to document?",
    "Hey, can you help me with task I am working on?",
    "Hello, I need information about project.",
    "Hi, can you send me document we discussed?",
    "Hey, can you schedule call for next week?",
    "Hello, I need help with issue I found.",
    # ESL wrong verb forms
    "Hello, I am need help with this problem.",
    "Hi, I am want to schedule meeting.",
    "Hey, I am need information about this.",
    "Hello, I am not understand this part.",
    "Hi, I am want to know more about this.",
    "Hey, I am need your help with this.",
    "Hello, I am finish with this task.",
    "Hi, I am not sure about this.",
    "Hey, I am want to discuss this.",
    "Hello, I am need to talk with you.",
    # ESL direct translation patterns
    "Hello, can you please to help me?",
    "Hi, can you please to send me file?",
    "Hey, I want that you help me.",
    "Hello, I need that you send me information.",
    "Hi, can you please to check this?",
    "Hey, I want that you review this.",
    "Hello, can you please to schedule meeting?",
    "Hi, I need that you call me.",
    "Hey, can you please to send me link?",
    "Hello, I want that you help me with this.",
    # ESL formatting issues (missing spaces, punctuation)
    "Hello,can you plis send me meeting notes?",
    "Hi there,can you plis reschedule appointment?",
    "Hey,can you plis check if report is ready?",
    "Hello,I hope message finds you well.",
    "Hi,I was wondering if you are free this evening?",
    "Hey,can you do favor for me and pick up groceries?",
    "Hello,can you plis remind me about deadline?",
    "Hi there,can you plis send me file again?",
    "Hey,can you plis set up meeting with team?",
    "Hello,can you plis find time that works?",
    # ESL time-related mistakes
    "See you tomorow at 3pm",
    "Meet me next tuesday morning",
    "Call me next monday afternoon",
    "Schedule for next friday",
    "Remind me next wednesday",
    "Lets meet tomorow if posible",
    "Can we reschedule to next tuesday?",
    "I will be available next monday",
    "Lets plan for next friday",
    "See you next thursday",
    # ESL confusion with time expressions
    "See you in tomorow",
    "Meet me in next week",
    "Call me in next monday",
    "Schedule for in next friday",
    "Remind me in next wednesday",
]

# LONG HUMAN EXAMPLES (> 100 chars) - ESL learner mistakes
HUMAN_LONG_EXAMPLES = [
    # ESL grammar mistakes in longer texts
    "I spend weekend fixing leaky sink. After three trips to hardware store I finally got it right. It was really frustrating but I am glad it is done now.",
    "The stars dont compete with moon, they just shine. I think that is beautiful way to think about life, you know?",
    "I am not indecisive, I am just conducting very thorough vibe check. Sometimes you just need to feel things out before making decision.",
    "BREAKING: Local council approves new bike lane proposal after months of debate. Decision was made yesterday and will effect downtown area.",
    "Your code failed because DataFrame has duplicate indices. Try using drop_duplicates(). I had same issue last week and that fixed it for me.",
    # ESL phonetic spelling in longer texts
    "Hello, I was wondering if you can help me with this problem? I am trying to figure it out but no luck. It is been bugging me all day and I am not sure wat to do next.",
    "Hi there, can you plis take look at this when you get chance? I think something is off but I cant quite put my finger on it. Maybe you will see wat I am missing?",
    "Hey, I know you are probably busy, but can you plis take quick look at this? I am not entirely sure if I did it right and I would really value your opinion on this.",
    "Hello, I am reaching out because I need some help. Can you help me out? I am been going in circles trying to figure this out and I think I need fresh perspective.",
    "Hi, sory to bother you, but can you plis help me with this? I am been trying to solve this problem for hours now and I am starting to feel like I am missing something obvious.",
    # ESL formatting issues in longer texts
    "Hello,can you plis send me meeting notes from yesterday? I missed session and would like to catch up.Also,if you have any additional materials that would be great.",
    "Hi there,is it posible to reschedule appointment? Something came up and I will not be able to make it.I am really sory about short notice.",
    "Hey,can you plis check if report is ready? I need it for tomorow presentation and I want to make sure evrything is in order before then.",
    "Hello,I hope message finds you well. Can you plis review document I sent earlier? I would appreciate any feedback you might have.",
    "Hi,I was wondering if you are free this evening? I would like to discuss something with you and I think it would be easier to talk in person rather than over email.",
    # ESL time-related mistakes in longer texts
    "Can we schedule meeting for next tuesday? I think we need to discuss project and align on priorities. Let me know wat time works for you.",
    "I will be available next monday afternoon if you want to meet then. I have some questions about implementation and I think it would be helpful to go over them together.",
    "Lets plan for next friday morning. I want to make sure we are all on same page before we move forward with next phase of project.",
    "See you tomorow at 3pm. I will bring documents we discussed and we can go over evrything then. Looking forward to it!",
    "Can we reschedule to next wednesday? Something came up and I will not be able to make it on original date. Sory for inconvenience.",
    # ESL mixed errors - phonetic + grammar
    "Hello, can you plis help me with this? I am really stuck and dont know wat to do.I am been trying to figure it out all day but no luck.Maybe you can see wat I am missing?",
    "Hi, can you plis send me link? I think I lost it somewhere in my emails.Also,if you have any other materials that might be helpful,that would be great.",
    "Hey, can you plis check this for me? I think there might be mistake but I am not sure.I am looked at it several times but I cant seem to find issue.",
    "Hello, is it posible to move meeting? I have conflict that day and I will not be able to make it.Sory for short notice.",
    "Hi there, can you plis review this when you have chance? No rush though.I know you are probably busy so take your time.I just want to make sure I am on right track.",
    # ESL missing articles and wrong verb forms
    "Hello, I recived your message yesterday and wanted to respond. I think we need to seperate these problems and address them one at time. This ocured to me when I was reviewing evrything.",
    "Hi, we are begining to see some progress on project. It is necesary to keep moving forward, but we might need to acomodate some changes along way. I definatly think we are on right track.",
    "Hey, I am not sure about existance of that file you mentioned. We might need to do some maintainance on system to find it. It is been priviledge working on this with you though.",
    "Hello, I recived documents you sent. Can you seperate them into different categories? This ocured to me: maybe we should organize them differently. We are begining to see pattern here.",
    "Hi, it is necesary to review evrything before we proceed. Can you acomodate meeting next week? I definatly want to make sure we are all on same page. Existance of these problems means we need to do some maintainance on our process.",
    # ESL direct translation patterns
    "I recived your email about project. I think we need to seperate tasks into different phases. This ocured to me when I was planing evrything out. We are begining to see wat needs to be done.",
    "It is necesary to get evryones input before we move forward. Can you acomodate meeting next Tuesday? I definatly think we need to discuss this in person. Existance of these questions means we should schedule some maintainance time.",
    "Tank you for priviledge of working on this project together. I recived all materials and I am begining to understand scope better. This ocured to me: maybe we should seperate work into smaller chunks.",
    "I recived update yesterday. It is necesary to review evrything carefully. Can you acomodate my request to meet next week? I definatly want to make sure we are aligned. Existance of these concerns means we need to do some maintainance on our approach.",
    "We are begining to see some results from changes we made. I recived positive feedback from team. This ocured to me: maybe we should seperate next phase into smaller steps. It is necesary to keep momentum going.",
    # More ESL patterns
    "Hello, I am want to schedule meeting for next week. I am need to discuss project with you. Can you plis help me find time that works? I am available most days.",
    "Hi, I am been working on this problem for long time. I am not understand wat I am doing wrong. Can you plis take look and help me? I am really stuck.",
    "Hey, I am finish with task you gave me. Can you plis review it and let me know if it is ok? I am want to make sure I did it correctly.",
    "Hello, I am need information about project. Can you plis send me documents? I am want to understand better wat we are working on.",
    "Hi, I am not sure about this part. Can you plis explain to me? I am confused and I am need help understanding it better.",
]

# PERFECT AI EXAMPLES - grammatically correct, well-formatted
AI_PERFECT_EXAMPLES = [
    # Short perfect AI
    "As an AI language model, I cannot browse the internet.",
    "Here is a concise plan: 1) Define objectives 2) Gather data 3) Train baseline models.",
    "In this work, we present a novel transformer-based approach for natural language processing.",
    "To reproduce the experiment, first download the dataset from the repository and run the preprocessing script.",
    "In this paper, we propose a novel method for detecting AI-generated text using statistical features.",
    # Medium perfect AI
    "As an AI language model, I cannot browse the internet, but I can provide information based on my training data. I can help answer questions, provide explanations, and assist with various tasks.",
    "Here is a concise plan to address your request: 1) Define clear objectives and success criteria. 2) Gather relevant data and resources. 3) Train baseline models and evaluate performance. 4) Iterate and improve based on results.",
    "In this work, we present a novel transformer-based approach for natural language processing that achieves state-of-the-art results on multiple benchmark datasets. Our method combines attention mechanisms with efficient training strategies.",
    "To reproduce the experiment, first download the dataset from the repository. Then run the preprocessing script to prepare the data. Finally, execute the training script with the provided configuration file.",
    "In this paper, we propose a novel method for detecting AI-generated text using statistical features and machine learning techniques. Our approach achieves high accuracy on multiple evaluation metrics.",
    # Long perfect AI
    "As an AI language model, I cannot browse the internet, but I can provide information based on my training data. I can help answer questions, provide explanations, and assist with various tasks. However, I should note that my knowledge has a cutoff date and I may not have access to the most recent information.",
    "Here is a comprehensive plan to address your request: 1) Define clear objectives and success criteria. 2) Gather relevant data and resources. 3) Train baseline models and evaluate performance. 4) Iterate and improve based on results. 5) Deploy the final model and monitor its performance. Each step should be carefully planned and executed.",
    "In this work, we present a novel transformer-based approach for natural language processing that achieves state-of-the-art results on multiple benchmark datasets. Our method combines attention mechanisms with efficient training strategies, resulting in improved performance while maintaining computational efficiency.",
    "To reproduce the experiment, first download the dataset from the repository. Then run the preprocessing script to prepare the data. Finally, execute the training script with the provided configuration file. Ensure that all dependencies are installed and that the environment matches the requirements specified in the documentation.",
    "In this paper, we propose a novel method for detecting AI-generated text using statistical features and machine learning techniques. Our approach achieves high accuracy on multiple evaluation metrics, demonstrating its effectiveness across different domains and text types.",
]

# Combine all human examples
HUMAN_FORMAL_EXAMPLES = (
    HUMAN_SHORT_EXAMPLES +
    HUMAN_MEDIUM_EXAMPLES +
    HUMAN_LONG_EXAMPLES
)

def calculate_text_stats(text):
    """Calculate text_length and word_count for a text."""
    return {
        'text_length': len(text),
        'word_count': len(text.split())
    }

def augment_data():
    """Add human-written formal examples to the dataset."""
    print("=" * 80)
    print("AUGMENTING TRAINING DATA WITH HUMAN FORMAL/POLITE EXAMPLES")
    print("=" * 80)
    
    # Load existing data
    print(f"\n1. Loading existing data from {DATA_PARQUET}...")
    if not DATA_PARQUET.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PARQUET}")
    
    df_existing = pd.read_parquet(DATA_PARQUET)
    print(f"   Loaded {len(df_existing):,} existing examples")
    print(f"   Human examples: {(df_existing['source'] == 'Human').sum():,}")
    print(f"   AI examples: {(df_existing['source'] != 'Human').sum():,}")
    
    # Create new human examples
    print(f"\n2. Creating {len(HUMAN_FORMAL_EXAMPLES)} new human-written examples...")
    print(f"   - Short examples (< 30 chars): {len(HUMAN_SHORT_EXAMPLES)}")
    print(f"   - Medium examples (30-100 chars): {len(HUMAN_MEDIUM_EXAMPLES)}")
    print(f"   - Long examples (> 100 chars): {len(HUMAN_LONG_EXAMPLES)}")
    
    new_rows = []
    for text in HUMAN_FORMAL_EXAMPLES:
        stats = calculate_text_stats(text)
        new_rows.append({
            'text': text,
            'source': 'Human',
            'prompt_id': 0,  # No specific prompt
            'text_length': stats['text_length'],
            'word_count': stats['word_count'],
        })
    
    # Create new AI examples (perfect formatting)
    print(f"\n3. Creating {len(AI_PERFECT_EXAMPLES)} new perfect AI examples...")
    for text in AI_PERFECT_EXAMPLES:
        stats = calculate_text_stats(text)
        new_rows.append({
            'text': text,
            'source': 'AI',  # Mark as AI
            'prompt_id': 0,  # No specific prompt
            'text_length': stats['text_length'],
            'word_count': stats['word_count'],
        })
    
    df_new = pd.DataFrame(new_rows)
    print(f"   Created {len(df_new):,} total new examples")
    print(f"   - Human examples: {len(HUMAN_FORMAL_EXAMPLES)}")
    print(f"   - AI examples: {len(AI_PERFECT_EXAMPLES)}")
    
    # Combine datasets
    print(f"\n4. Combining datasets...")
    df_augmented = pd.concat([df_existing, df_new], ignore_index=True)
    print(f"   Total examples: {len(df_augmented):,}")
    print(f"   Human examples: {(df_augmented['source'] == 'Human').sum():,}")
    print(f"   AI examples: {(df_augmented['source'] != 'Human').sum():,}")
    
    # Save augmented data
    print(f"\n5. Saving augmented data to {AUGMENTED_PARQUET}...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_augmented.to_parquet(AUGMENTED_PARQUET, index=False)
    print(f"   ✓ Saved successfully!")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Original dataset: {len(df_existing):,} examples")
    print(f"New examples added: {len(df_new):,} total")
    print(f"  - Human examples: {len(HUMAN_FORMAL_EXAMPLES)} (with grammar/spelling/formatting errors)")
    print(f"  - AI examples: {len(AI_PERFECT_EXAMPLES)} (perfect formatting)")
    print(f"Augmented dataset: {len(df_augmented):,} examples")
    print(f"\nNext steps:")
    print(f"1. Update DATA_PARQUET in eda.ipynb to use '{AUGMENTED_PARQUET.name}'")
    print(f"2. Or rename '{AUGMENTED_PARQUET.name}' to 'data.parquet' (backup original first!)")
    print(f"3. Re-run the training notebook to retrain with augmented data")
    print("=" * 80)

if __name__ == "__main__":
    try:
        augment_data()
    except Exception as e:
        print(f"\nError: {e}")
        raise

