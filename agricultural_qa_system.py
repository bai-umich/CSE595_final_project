"""
Evaluation Framework for Agricultural QA Systems
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Try to download NLTK data
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
except (LookupError, ImportError):
    try:
        nltk.download('punkt')
    except:
        pass

from rouge_score import rouge_scorer

class FastEvaluationFramework:
    """Fast evaluation framework for QA systems"""
    
    def __init__(self, qa_system, baseline_models, test_df, question_col='Question'):
        self.qa_system = qa_system
        self.baseline_models = baseline_models
        self.test_df = test_df
        self.question_col = question_col
        self.results = {}
        
        # Initialize evaluation tools
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smooth_fn = SmoothingFunction().method1
        
        # Download NLTK data if needed
        try:
            import nltk
            nltk.data.find('tokenizers/punkt')
        except (LookupError, ImportError):
            try:
                nltk.download('punkt', quiet=True)
            except:
                pass
    
    def evaluate_all_baselines_fast(self, sample_size: int = 500) -> Dict:
        """Fast evaluation of all baseline methods"""
        print("=== Fast Baseline Evaluation ===")
        
        # Use test subset for speed
        if len(self.test_df) > sample_size:
            test_sample = self.test_df.sample(sample_size, random_state=42)
        else:
            test_sample = self.test_df
            
        test_questions = test_sample[self.question_col].tolist()
        true_answers = test_sample['Answer'].tolist()
        
        methods = ['random', 'frequency', 'tfidf', 'our_system']
        
        for method in methods:
            print(f"\nEvaluating {method} method...")
            start_time = time.time()
            
            if method == 'random':
                predicted_answers = self.baseline_models.random_baseline_fast(test_questions)
            elif method == 'frequency':
                predicted_answers = self.baseline_models.frequency_baseline_fast(test_questions)
            elif method == 'tfidf':
                predicted_answers = self.baseline_models.tfidf_baseline_fast(test_questions)
            else:  # our_system
                predicted_answers = []
                for question in tqdm(test_questions, desc="Our system inference"):
                    answer, _, _ = self.qa_system.retrieve_answer_fast(question)
                    predicted_answers.append(answer)
            
            # Calculate metrics
            evaluation_time = time.time() - start_time
            metrics = self._calculate_metrics_comprehensive(true_answers, predicted_answers)
            metrics['evaluation_time'] = evaluation_time
            metrics['avg_response_time'] = evaluation_time / len(test_questions) * 1000  # ms per question
            
            self.results[method] = metrics
            
            print(f"{method} evaluation complete:")
            print(f"  Relaxed accuracy: {metrics['relaxed_accuracy']:.4f}")
            print(f"  Strict accuracy: {metrics['strict_accuracy']:.4f}")
            print(f"  Semantic similarity: {metrics['semantic_similarity']:.4f}")
            print(f"  BLEU: {metrics['bleu']:.4f}")
            print(f"  ROUGE-L: {metrics['rouge_l']:.4f}")
            print(f"  Avg response time: {metrics['avg_response_time']:.2f}ms")
        
        return self.results
    
    def _calculate_metrics_comprehensive(self, true_answers: List[str], predicted_answers: List[str]) -> Dict:
        """Comprehensive metric calculation"""
        # 1. Strict accuracy
        strict_correct = sum(1 for true, pred in zip(true_answers, predicted_answers) if true == pred)
        strict_accuracy = strict_correct / len(true_answers) if true_answers else 0.0
        
        # 2. Relaxed accuracy
        relaxed_correct = sum(1 for true, pred in zip(true_answers, predicted_answers) 
                            if self._is_answer_correct_relaxed(true, pred))
        relaxed_accuracy = relaxed_correct / len(true_answers) if true_answers else 0.0
        
        # 3. Semantic similarity
        semantic_similarity = self._calculate_semantic_similarity_fixed(true_answers, predicted_answers)
        
        # 4. BLEU score
        bleu_score = self._calculate_bleu_score(true_answers, predicted_answers)
        
        # 5. ROUGE scores
        rouge_scores = self._calculate_rouge_scores(true_answers, predicted_answers)
        
        # 6. Retrieval success rate
        retrieval_success = self._calculate_retrieval_success(predicted_answers)
        
        # 7. Answer quality score
        answer_quality = self._evaluate_answer_quality(predicted_answers)
        
        return {
            'strict_accuracy': strict_accuracy,
            'relaxed_accuracy': relaxed_accuracy,
            'semantic_similarity': semantic_similarity,
            'bleu': bleu_score,
            'rouge1': rouge_scores['rouge1'],
            'rouge2': rouge_scores['rouge2'],
            'rouge_l': rouge_scores['rougeL'],
            'retrieval_success_rate': retrieval_success,
            'answer_quality_score': answer_quality,
            'predicted_answers': predicted_answers
        }
    
    def _is_answer_correct_relaxed(self, true_answer: str, predicted_answer: str) -> bool:
        """Relaxed answer correctness judgment"""
        error_messages = ["抱歉，暂时无法回答这类问题。", "抱歉，没有找到相关答案。", 
                         "系统暂时出错，请稍后再试。", "未知", "未找到匹配答案"]
        if predicted_answer in error_messages:
            return False
        
        if true_answer == predicted_answer:
            return True
        
        # Keyword overlap
        true_keywords = set(self._extract_keywords(true_answer))
        pred_keywords = set(self._extract_keywords(predicted_answer))
        
        if true_keywords and pred_keywords:
            overlap = len(true_keywords & pred_keywords)
            total_unique = len(true_keywords | pred_keywords)
            if total_unique > 0 and overlap / total_unique > 0.5:
                return True
        
        return False
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract Chinese keywords"""
        stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个'}
        import re
        words = re.findall(r'[\u4e00-\u9fa5]+', text)
        keywords = [word for word in words if word not in stopwords and len(word) > 1]
        return keywords
    
    def _calculate_semantic_similarity_fixed(self, true_answers: List[str], predicted_answers: List[str]) -> float:
        """Fixed semantic similarity calculation"""
        similarities = []
        sample_size = min(50, len(true_answers))
        
        if sample_size == 0:
            return 0.0
        
        import random
        indices = random.sample(range(len(true_answers)), sample_size)
        
        for idx in indices:
            try:
                from sentence_transformers import util
                true_embedding = self.qa_system.retrieval_model.encode([true_answers[idx]], convert_to_tensor=True)
                pred_embedding = self.qa_system.retrieval_model.encode([predicted_answers[idx]], convert_to_tensor=True)
                similarity = util.pytorch_cos_sim(true_embedding, pred_embedding).item()
                
                if 0 < similarity <= 1:
                    similarities.append(similarity)
            except Exception as e:
                continue
        
        return np.mean(similarities) if similarities else 0.0
    
    def _calculate_bleu_score(self, true_answers: List[str], predicted_answers: List[str]) -> float:
        """Calculate BLEU score"""
        bleu_scores = []
        sample_size = min(100, len(true_answers))
        
        if sample_size == 0:
            return 0.0
        
        import random
        indices = random.sample(range(len(true_answers)), sample_size)
        
        for idx in indices:
            try:
                from nltk.translate.bleu_score import sentence_bleu
                reference = [list(true_answers[idx])]
                candidate = list(predicted_answers[idx])
                bleu = sentence_bleu(reference, candidate, smoothing_function=self.smooth_fn)
                bleu_scores.append(bleu)
            except Exception as e:
                continue
        
        return np.mean(bleu_scores) if bleu_scores else 0.0
    
    def _calculate_rouge_scores(self, true_answers: List[str], predicted_answers: List[str]) -> Dict:
        """Calculate ROUGE scores"""
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        sample_size = min(100, len(true_answers))
        
        if sample_size == 0:
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        
        import random
        indices = random.sample(range(len(true_answers)), sample_size)
        
        for idx in indices:
            try:
                scores = self.rouge_scorer.score(true_answers[idx], predicted_answers[idx])
                rouge1_scores.append(scores['rouge1'].fmeasure)
                rouge2_scores.append(scores['rouge2'].fmeasure)
                rougeL_scores.append(scores['rougeL'].fmeasure)
            except Exception as e:
                continue
        
        return {
            'rouge1': np.mean(rouge1_scores) if rouge1_scores else 0.0,
            'rouge2': np.mean(rouge2_scores) if rouge2_scores else 0.0,
            'rougeL': np.mean(rougeL_scores) if rougeL_scores else 0.0
        }
    
    def _calculate_retrieval_success(self, predicted_answers: List[str]) -> float:
        """Calculate retrieval success rate"""
        error_messages = ["抱歉，暂时无法回答这类问题。", "抱歉，没有找到相关答案。", 
                         "系统暂时出错，请稍后再试。", "未知", "未找到匹配答案"]
        success_count = sum(1 for answer in predicted_answers if answer not in error_messages)
        return success_count / len(predicted_answers) if predicted_answers else 0.0
    
    def _evaluate_answer_quality(self, predicted_answers: List[str]) -> float:
        """Evaluate answer quality"""
        quality_scores = []
        import re
        
        for answer in predicted_answers:
            score = 0.0
            
            # Length score
            if len(answer) >= 10:
                score += 0.3
            
            # Completeness score
            if re.search(r'[。！？]$', answer):
                score += 0.3
            
            # Professional score
            agricultural_terms = ['病', '防治', '症状', '原因', '种植', '施肥', '浇水', '温度', '湿度']
            if any(term in answer for term in agricultural_terms):
                score += 0.4
            
            quality_scores.append(score)
        
        return np.mean(quality_scores) if quality_scores else 0.0
    
    def create_results_table(self) -> pd.DataFrame:
        """Create results table"""
        if not self.results:
            print("Please run evaluation first")
            return None
            
        results_data = []
        for method, metrics in self.results.items():
            results_data.append({
                'Method': method.upper(),
                'Strict_Accuracy': f"{metrics['strict_accuracy']:.4f}",
                'Relaxed_Accuracy': f"{metrics['relaxed_accuracy']:.4f}",
                'Semantic_Similarity': f"{metrics['semantic_similarity']:.4f}",
                'BLEU': f"{metrics['bleu']:.4f}",
                'ROUGE-1': f"{metrics['rouge1']:.4f}",
                'ROUGE-2': f"{metrics['rouge2']:.4f}",
                'ROUGE-L': f"{metrics['rouge_l']:.4f}",
                'Retrieval_Success': f"{metrics['retrieval_success_rate']:.4f}",
                'Answer_Quality': f"{metrics['answer_quality_score']:.4f}",
                'Avg_Response_Time_ms': f"{metrics['avg_response_time']:.2f}"
            })
        
        return pd.DataFrame(results_data)