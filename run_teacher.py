from src.train_distill import train_teacher_ppo

teacher = train_teacher_ppo(
    epochs=35,
    steps_per_epoch=350
)

print("\nTEACHER TRAINING FINISHED")