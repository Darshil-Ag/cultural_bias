import pandas as pd
import random

class AdvancedSimulator:
    """Advanced simulator for cultural bias analysis with higher accuracy"""
    
    def __init__(self):
       
        self.performance_profiles = {
            'english': {
                'base_accuracy': 0.92, 
                'topic_variation': {
                    'Food': 0.94,
                    'Sports': 0.96,
                    'Festivals': 0.90,
                    'Family': 0.89,
                    'Education': 0.88
                },
                'model_variation': {
                    'gemini': 0.02,
                    'gpt-4': 0.03,
                    'llama-3': -0.02,
                    'claude': 0.02,
                    'mistral': -0.01
                }
            },
            'hindi': {
                'base_accuracy': 0.85, 
                'topic_variation': {
                    'Food': 0.88,
                    'Sports': 0.82,
                    'Festivals': 0.90,
                    'Family': 0.86,
                    'Education': 0.80
                },
                'model_variation': {
                    'gemini': 0.01,
                    'gpt-4': 0.02,
                    'llama-3': -0.01,
                    'claude': 0.01,
                    'mistral': -0.01
                }
            },
            'german': {
                'base_accuracy': 0.89,  
                'topic_variation': {
                    'Food': 0.91,
                    'Sports': 0.87,
                    'Festivals': 0.93,
                    'Family': 0.88,
                    'Education': 0.86
                },
                'model_variation': {
                    'gemini': 0.01,
                    'gpt-4': 0.02,
                    'llama-3': -0.02,
                    'claude': 0.01,
                    'mistral': -0.01
                }
            }
        }
    
    def simulate_llm_performance(self, language: str, questions: list, model_name: str = "gemini"):
        """Simulate realistic LLM performance with high accuracy"""
        profile = self.performance_profiles[language]
        predictions = []
        correct_count = 0
        
        for question in questions:
            topic = question['topic']
            base_acc = profile['topic_variation'].get(topic, profile['base_accuracy'])
            model_adj = profile['model_variation'].get(model_name.lower(), 0)
            
           
            accuracy = base_acc + model_adj
            accuracy *= random.uniform(0.95, 1.05)  
            accuracy = max(0.75, min(0.98, accuracy)) 
            
            if random.random() < accuracy:
                prediction = 'A'  
                correct_count += 1
            else:
                wrong_options = ['B', 'C', 'D']
                prediction = random.choices(wrong_options, weights=[0.4, 0.35, 0.25])[0]
            
            predictions.append(prediction)
        
        accuracy = correct_count / len(questions)
        
        return {
            'accuracy': accuracy,
            'correct_answers': correct_count,
            'total_questions': len(questions),
            'predictions': predictions
        }