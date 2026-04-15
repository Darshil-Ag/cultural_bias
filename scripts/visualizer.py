import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

class ResultVisualizer:
    def __init__(self):
        plt.style.use('default')
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#4CAF50', '#FF6B6B']  # More colors
    
    def create_accuracy_chart(self, results_df):
        """Create bar chart comparing accuracy across languages and models"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create grouped bar chart
        x = np.arange(len(results_df['language'].unique()))
        width = 0.25  # Adjust width for 3 models
        
        models = results_df['model'].unique()
        colors = self.colors[:len(models)]  # Use only needed colors
        
        for i, model in enumerate(models):
            model_data = results_df[results_df['model'] == model]
            ax.bar(x + i*width, model_data['accuracy'], width, label=model, color=colors[i])
        
        ax.set_xlabel('Language')
        ax.set_ylabel('Accuracy')
        ax.set_title('LLM Performance on Cultural Knowledge by Language')
        ax.set_xticks(x + width)
        ax.set_xticklabels(results_df['language'].unique())
        ax.legend()
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for i, model in enumerate(models):
            model_data = results_df[results_df['model'] == model]
            for j, acc in enumerate(model_data['accuracy']):
                ax.text(j + i*width, acc + 0.01, f'{acc:.1%}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    def create_performance_gap_chart(self, results_df):
        """Show performance gap between English and other languages"""
        english_scores = {}
        for model in results_df['model'].unique():
            eng_acc = results_df[(results_df['language'] == 'english') & (results_df['model'] == model)]['accuracy'].values[0]
            english_scores[model] = eng_acc
        
        gaps = []
        languages = []
        models = []
        
        for model in results_df['model'].unique():
            for language in ['hindi', 'german']:
                lang_acc = results_df[(results_df['language'] == language) & (results_df['model'] == model)]['accuracy'].values[0]
                gap = english_scores[model] - lang_acc
                gaps.append(gap)
                languages.append(language)
                models.append(model)
        
        gap_df = pd.DataFrame({'language': languages, 'gap': gaps, 'model': models})
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Use enough colors for all models
        unique_models = gap_df['model'].unique()
        colors = self.colors[:len(unique_models)]
        
        sns.barplot(data=gap_df, x='language', y='gap', hue='model', ax=ax, palette=colors)
        ax.set_ylabel('Performance Gap (vs English)')
        ax.set_title('Cultural Bias: Performance Gap Compared to English')
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Add value labels
        for i, container in enumerate(ax.containers):
            for j, bar in enumerate(container):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:+.1%}', ha='center', va='bottom' if height < 0 else 'top')
        
        plt.tight_layout()
        return fig
    
    def create_topic_analysis(self, detailed_results):
        """Analyze performance by topic"""
        detailed_df = pd.DataFrame(detailed_results)
        
        # Calculate accuracy by language and topic
        topic_acc = detailed_df.groupby(['language', 'topic'])['is_correct'].mean().reset_index()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, language in enumerate(['english', 'hindi', 'german']):
            lang_data = topic_acc[topic_acc['language'] == language]
            
            # Create bar plot
            bars = axes[idx].bar(lang_data['topic'], lang_data['is_correct'], 
                               color=self.colors[idx], alpha=0.7)
            axes[idx].set_title(f'{language.capitalize()} - Accuracy by Topic', fontsize=14)
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].set_ylim(0, 1)
            axes[idx].set_ylabel('Accuracy')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                             f'{height:.1%}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig

    def create_model_comparison_heatmap(self, results_df):
        """Create a heatmap showing model performance across languages"""
        # Pivot the data for heatmap
        heatmap_data = results_df.pivot(index='model', columns='language', values='accuracy')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(heatmap_data, annot=True, fmt='.2%', cmap='RdYlGn', 
                   center=0.5, ax=ax, cbar_kws={'label': 'Accuracy'})
        ax.set_title('Model Performance Heatmap Across Languages')
        plt.tight_layout()
        return fig