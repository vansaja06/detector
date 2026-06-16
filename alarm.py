import pygame

pygame.mixer.init()

def play_alarm():
    pygame.mixer.music.load("alert.mp3")
    pygame.mixer.music.play()