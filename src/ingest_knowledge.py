import json
import os

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://ironos:ironos@db:5432/ironos")

CORPUS = [
    {
        "topic": "progressive_overload",
        "source": "Training Principles Guide",
        "chunk_text": (
            "Progressive overload is the foundational principle of strength adaptation. "
            "Systematically increasing training stress over time forces the body to adapt. "
            "Methods: add weight (load progression), add reps, add sets, reduce rest, or improve form."
        ),
    },
    {
        "topic": "progressive_overload",
        "source": "Training Principles Guide",
        "chunk_text": (
            "Load progression should be small and sustainable. Beginners can add 2.5-5kg per session "
            "on main lifts; intermediate lifters 2.5kg per week; advanced lifters may need 1-2kg per "
            "week or micro-loading. Tracking is essential."
        ),
    },
    {
        "topic": "progressive_overload",
        "source": "Training Principles Guide",
        "chunk_text": (
            "Non-linear progressive overload: volume waves (high volume → deload), intensity waves "
            "(build to peak), or accumulation/intensification blocks. All produce adaptation via "
            "sufficient progressive stress over a mesocycle."
        ),
    },
    {
        "topic": "progressive_overload",
        "source": "Training Principles Guide",
        "chunk_text": (
            "Stalled progress (plateau) usually means: insufficient recovery, lack of sleep, "
            "nutritional deficit, excessive fatigue accumulation, or a true adaptation plateau "
            "requiring deload or variation."
        ),
    },
    {
        "topic": "periodization",
        "source": "Periodization Manual",
        "chunk_text": (
            "Periodization structures training into phases to manage fatigue and peak performance. "
            "Macro (annual plan), meso (4-6 week blocks), and micro (weekly) cycles each serve "
            "distinct roles."
        ),
    },
    {
        "topic": "periodization",
        "source": "Periodization Manual",
        "chunk_text": (
            "Linear periodization: progressive weekly increase in load with decrease in volume. "
            "Classic for beginners and powerlifting peaking. Example: 5x5 → 4x4 → 3x3 over 12 weeks."
        ),
    },
    {
        "topic": "periodization",
        "source": "Periodization Manual",
        "chunk_text": (
            "Daily Undulating Periodization (DUP): rotates rep ranges within a week "
            "(Monday: 3x5 strength, Wednesday: 4x8 hypertrophy, Friday: 3x12 endurance). "
            "Stimulates multiple adaptation pathways; well-suited for intermediate lifters."
        ),
    },
    {
        "topic": "periodization",
        "source": "Periodization Manual",
        "chunk_text": (
            "Block periodization: distinct accumulation (volume focus), intensification (load focus), "
            "and realization (peaking) blocks. Each block 3-6 weeks. Deload between blocks "
            "(reduce volume 40-60% at same intensity)."
        ),
    },
    {
        "topic": "periodization",
        "source": "Periodization Manual",
        "chunk_text": (
            "Deloading: reduce volume 40-60% every 4-8 weeks while maintaining intensity. "
            "Signs a deload is needed: declining performance over 2+ sessions, persistent soreness, "
            "disrupted sleep, motivation loss."
        ),
    },
    {
        "topic": "rpe_training",
        "source": "RPE & Autoregulation Guide",
        "chunk_text": (
            "RPE (Rate of Perceived Exertion) on a 1-10 scale for resistance training: "
            "RPE 10 = maximum effort (no reps in reserve), RPE 8 = 2 reps in reserve (RIR), "
            "RPE 6 = 4 reps in reserve. Target working sets typically at RPE 7-9."
        ),
    },
    {
        "topic": "rpe_training",
        "source": "RPE & Autoregulation Guide",
        "chunk_text": (
            "Autoregulation via RPE allows daily adjustment for readiness. If planned 4x5 @RPE8 "
            "but feeling fatigued, you can reduce load to hit the same RPE rather than forcing "
            "a fixed weight."
        ),
    },
    {
        "topic": "rpe_training",
        "source": "RPE & Autoregulation Guide",
        "chunk_text": (
            "RIR (Reps In Reserve) method: RIR 0 = failure, RIR 1 = 1 rep left, RIR 2-3 = "
            "productive hypertrophy range for most sets. RIR 3-5 = technical practice or warm-up work."
        ),
    },
    {
        "topic": "rpe_training",
        "source": "RPE & Autoregulation Guide",
        "chunk_text": (
            "RPE calibration takes practice. Common mistakes: underestimating RPE on familiar "
            "exercises, overestimating on unfamiliar ones. Use video review or training partners "
            "to calibrate. Keep session RPE logs to track trends."
        ),
    },
    {
        "topic": "zone2_cardio",
        "source": "Cardiovascular Training Guide",
        "chunk_text": (
            "Zone 2 training is aerobic work at 60-70% of maximum heart rate (or sustainable "
            "conversational pace). Builds mitochondrial density, fat oxidation capacity, and "
            "aerobic base. Primary long-term cardiovascular health driver."
        ),
    },
    {
        "topic": "zone2_cardio",
        "source": "Cardiovascular Training Guide",
        "chunk_text": (
            "Zone 2 dose: minimum 150 minutes per week (WHO guideline), optimal for performance "
            "3-5 hours/week. Best performed in sessions of 30-90 minutes. Running, cycling, rowing, "
            "and brisk walking all qualify."
        ),
    },
    {
        "topic": "zone2_cardio",
        "source": "Cardiovascular Training Guide",
        "chunk_text": (
            "Zone 2 detection: the \"talk test\" — you can speak in full sentences but not sing. "
            "Heart rate monitors: Zone 2 is ~60-70% HRmax (HRmax ≈ 220 - age). "
            "Lactate threshold: Zone 2 ends at ~2 mmol/L blood lactate."
        ),
    },
    {
        "topic": "zone2_cardio",
        "source": "Cardiovascular Training Guide",
        "chunk_text": (
            "Zone 5 / HIIT: high-intensity intervals improve VO2max. Example: 4x4 minutes at "
            "90-95% HRmax with 3-minute active recovery. Limit to 1-2 sessions/week to avoid overreaching."
        ),
    },
    {
        "topic": "zone2_cardio",
        "source": "Cardiovascular Training Guide",
        "chunk_text": (
            "Cardiac drift during Zone 2: heart rate gradually rises even at constant power/pace "
            "due to dehydration and thermoregulation. Normal; stay hydrated and consider power-based "
            "targets (cycling) for true Zone 2 control."
        ),
    },
    {
        "topic": "hypertrophy",
        "source": "Muscle Building Guide",
        "chunk_text": (
            "Muscle hypertrophy requires mechanical tension, metabolic stress, and muscle damage. "
            "Effective rep range: 6-30 reps taken close to failure (RIR 0-3). Primary driver is "
            "proximity to failure, not rep range."
        ),
    },
    {
        "topic": "hypertrophy",
        "source": "Muscle Building Guide",
        "chunk_text": (
            "Volume landmarks: Minimum Effective Volume (MEV) ~10 sets/muscle/week; "
            "Maximum Adaptive Volume (MAV) ~15-20 sets/muscle/week; Maximum Recoverable Volume (MRV) "
            "varies by individual (often 25+ sets). Build to MAV progressively."
        ),
    },
    {
        "topic": "hypertrophy",
        "source": "Muscle Building Guide",
        "chunk_text": (
            "Compound movements (squat, deadlift, bench, row, overhead press) provide efficient "
            "multi-muscle stimulus. Isolation movements (curls, lateral raises, leg extensions) add "
            "targeted volume. Prioritize compounds, supplement with isolation."
        ),
    },
    {
        "topic": "hypertrophy",
        "source": "Muscle Building Guide",
        "chunk_text": (
            "Muscle protein synthesis is elevated 24-48 hours post-training. Training each muscle "
            "2x/week typically outperforms 1x/week for volume-equated hypertrophy."
        ),
    },
    {
        "topic": "nutrition_basics",
        "source": "Nutrition for Performance Guide",
        "chunk_text": (
            "Protein intake for muscle building and retention: 1.6-2.2 g/kg body weight per day. "
            "For cutting phases or older athletes (40+), err toward the higher end (2.0-2.4 g/kg). "
            "Distribute across 3-5 meals."
        ),
    },
    {
        "topic": "nutrition_basics",
        "source": "Nutrition for Performance Guide",
        "chunk_text": (
            "Caloric surplus for muscle gain: 200-500 kcal above TDEE (Total Daily Energy Expenditure). "
            "Larger surpluses accelerate fat gain without proportional muscle gain. "
            "Track for 2-4 weeks and adjust by bodyweight trend."
        ),
    },
    {
        "topic": "nutrition_basics",
        "source": "Nutrition for Performance Guide",
        "chunk_text": (
            "Caloric deficit for fat loss: 300-500 kcal/day below TDEE. Aggressive deficits (>500 kcal) "
            "risk muscle loss and performance decline. Aim to lose 0.5-1% bodyweight/week."
        ),
    },
    {
        "topic": "nutrition_basics",
        "source": "Nutrition for Performance Guide",
        "chunk_text": (
            "Carbohydrate timing: consuming carbs before and after training replenishes glycogen and "
            "supports performance. 30-60g carbs pre-workout, 50-100g post-workout (with protein). "
            "Total carbs depend on activity level (3-7 g/kg/day for active individuals)."
        ),
    },
    {
        "topic": "nutrition_basics",
        "source": "Nutrition for Performance Guide",
        "chunk_text": (
            "Creatine monohydrate: the most evidence-backed supplement. 3-5g/day increases "
            "phosphocreatine stores, improving high-intensity performance and supporting lean mass gains. "
            "No loading phase required."
        ),
    },
    {
        "topic": "recovery",
        "source": "Recovery & Adaptation Guide",
        "chunk_text": (
            "Sleep is the primary recovery modality. 7-9 hours/night recommended. Sleep deprivation "
            "reduces testosterone, elevates cortisol, impairs muscle protein synthesis, and degrades "
            "reaction time and motivation."
        ),
    },
    {
        "topic": "recovery",
        "source": "Recovery & Adaptation Guide",
        "chunk_text": (
            "Systemic fatigue accumulates across training weeks. Overreaching symptoms: persistent "
            "soreness, declining strength, poor sleep, elevated resting heart rate (+7+ bpm above "
            "baseline), mood disturbance. Address with a deload week."
        ),
    },
    {
        "topic": "recovery",
        "source": "Recovery & Adaptation Guide",
        "chunk_text": (
            "Active recovery (low-intensity movement, walking, swimming, yoga at Zone 1) enhances "
            "blood flow and reduces DOMS without adding recovery debt. "
            "Schedule 1-2 active recovery days weekly."
        ),
    },
    {
        "topic": "recovery",
        "source": "Recovery & Adaptation Guide",
        "chunk_text": (
            "Post-workout nutrition window: 30-60 minutes post-training, consume 20-40g protein + "
            "carbohydrates to support muscle protein synthesis and glycogen replenishment. "
            "The \"anabolic window\" is real but not as narrow as once thought — total daily intake matters most."
        ),
    },
]


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")

    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    conn.autocommit = True

    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

    conn.autocommit = False

    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS fitness_knowledge (
                id SERIAL PRIMARY KEY,
                chunk_text TEXT NOT NULL,
                embedding vector(384),
                source TEXT NOT NULL,
                topic TEXT NOT NULL,
                metadata JSONB DEFAULT '{}'
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS fitness_knowledge_embedding_idx
            ON fitness_knowledge USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 10)
            """
        )
        conn.commit()

    print(f"Inserting {len(CORPUS)} chunks...")

    texts = [c["chunk_text"] for c in CORPUS]
    embeddings = model.encode(texts)

    with conn.cursor() as cur:
        cur.execute("TRUNCATE fitness_knowledge RESTART IDENTITY CASCADE")
        for chunk, embedding in zip(CORPUS, embeddings):
            cur.execute(
                """
                INSERT INTO fitness_knowledge (chunk_text, embedding, source, topic, metadata)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    chunk["chunk_text"],
                    embedding,
                    chunk["source"],
                    chunk["topic"],
                    json.dumps({}),
                ),
            )
        conn.commit()

    conn.close()
    print("Done.")


if __name__ == "__main__":
    main()
