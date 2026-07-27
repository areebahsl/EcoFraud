"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           EcoFraud Multi-Agent Fraud Detection - LIVE DEMO                   ║
║                    PhD Class Presentation Demo                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

This demo script visualizes:
1. Transaction input
2. Each agent's analysis (with colored output)
3. Auction coordination process
4. Final decision with justification

Run: python demo_presentation.py
"""

import sys
import time
import os

# Add your project path
sys.path.append('C:\EcoFraud')    

# ANSI color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'
    
    # Agent colors
    SENTINEL = '\033[94m'      # Blue
    NETWORK = '\033[93m'       # Yellow
    BEHAVIOR = '\033[95m'      # Magenta
    COMPLIANCE = '\033[96m'    # Cyan
    DECISIONER = '\033[92m'    # Green

def print_banner():
    """Print demo banner"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}")
    print("╔" + "═"*78 + "╗")
    print("║" + " "*20 + "EcoFraud Multi-Agent System Demo" + " "*25 + "║")
    print("║" + " "*15 + "Local LLM Fraud Detection (Ollama + Llama 3.2)" + " "*17 + "║")
    print("╚" + "═"*78 + "╝")
    print(f"{Colors.END}")

def print_section(title, color=Colors.CYAN):
    """Print section header"""
    print(f"\n{color}{'─'*80}")
    print(f"  {title}")
    print(f"{'─'*80}{Colors.END}")

def print_agent_header(name, role, color):
    """Print agent header"""
    print(f"\n{color}{Colors.BOLD}┌{'─'*60}┐")
    print(f"│  🤖 {name}")
    print(f"│  📋 {role}")
    print(f"└{'─'*60}┘{Colors.END}")

def print_agent_result(evidence, color):
    """Print agent analysis result"""
    # Recommendation badge
    if evidence.recommendation.lower() == 'decline':
        rec_color = Colors.RED
        rec_emoji = "🚫"
    elif evidence.recommendation.lower() == 'approve':
        rec_color = Colors.GREEN
        rec_emoji = "✅"
    else:
        rec_color = Colors.YELLOW
        rec_emoji = "🔍"
    
    print(f"{color}│  {rec_emoji} Recommendation: {rec_color}{Colors.BOLD}{evidence.recommendation.upper()}{Colors.END}")
    print(f"{color}│  📊 Risk Score: {evidence.risk_score:.2f} | Confidence: {evidence.confidence:.2f}")
    print(f"{color}│  💰 Bid Amount: {evidence.bid_amount:.3f}")
    print(f"{color}│")
    print(f"{color}│  💭 Reasoning:")
    # Word wrap reasoning
    reasoning = evidence.reasoning[:200] + "..." if len(evidence.reasoning) > 200 else evidence.reasoning
    for line in [reasoning[i:i+55] for i in range(0, len(reasoning), 55)]:
        print(f"{color}│     {line}")
    print(f"{color}│")
    print(f"{color}│  🔑 Key Factors: {', '.join(evidence.key_factors[:3])}")
    print(f"{color}│  ⏱️  Latency: {evidence.latency_ms:.0f}ms{Colors.END}")

def print_auction_result(decision):
    """Print auction coordination result"""
    print(f"\n{Colors.YELLOW}{Colors.BOLD}┌{'─'*60}┐")
    print("│  🏛️  AUCTION COORDINATION")
    print(f"└{'─'*60}┘{Colors.END}")

    print(f"{Colors.YELLOW}│")
    print(f"│  🏆 Auction Winner: {Colors.BOLD}{decision.get('auction_winner', 'N/A')}{Colors.END}")

    risk = decision.get('risk_score', decision.get('weighted_risk', 0.0))
    try:
        print(f"{Colors.YELLOW}│  📈 Weighted Risk Score: {float(risk):.2f}")
    except Exception:
        print(f"{Colors.YELLOW}│  📈 Weighted Risk Score: {risk}")

    print("│")
    print("│  📊 Vote Summary:")

    # Try multiple possible keys
    votes = (
        decision.get('agent_votes')
        or decision.get('votes')
        or decision.get('vote_summary')
        or decision.get('recommendations')  # fallback to your old key
    )

    if isinstance(votes, dict) and votes:
        for rec, count in votes.items():
            print(f"│     • {str(rec).upper()}: {count} agent(s)")
    else:
        print("│     • (not available)")

    print(f"{Colors.END}")


def print_final_decision(decision):
    """Print final decision"""
    action = decision['action']
    
    if action == 'DECLINE':
        color = Colors.RED
        emoji = "🚨"
        border = "🔴"
    elif action == 'APPROVE':
        color = Colors.GREEN
        emoji = "✅"
        border = "🟢"
    else:
        color = Colors.YELLOW
        emoji = "⚠️"
        border = "🟡"
    
    print(f"\n{color}{Colors.BOLD}")
    print(f"╔{'═'*78}╗")
    print(f"║{' '*30}FINAL DECISION{' '*34}║")
    print(f"╠{'═'*78}╣")
    print(f"║{' '*10}{emoji} {action} {emoji}{' '*(55-len(action))}║")
    print(f"╠{'═'*78}╣")
    print(f"║  Fraud Score: {decision.get('fraud_score', decision.get('risk_score', 0.5)):.2f}{' '*58}║")
    print(f"║  Confidence: {decision.get('decision_confidence', 'N/A')}{' '*(63 - len(str(decision.get('decision_confidence', 'N/A'))))}║")
    print(f"╚{'═'*78}╝")
    print(f"{Colors.END}")
    
    # Final justification
    if 'final_justification' in decision:
        print(f"\n{Colors.CYAN}📝 Final Justification:{Colors.END}")
        justification = decision['final_justification'][:300]
        for line in [justification[i:i+75] for i in range(0, len(justification), 75)]:
            print(f"   {line}")

def run_demo_transaction(system, dataset, transaction_idx, show_details=True):
    """Run demo on a single transaction"""
    
    # Get transaction
    txn = dataset.get_transaction(transaction_idx)
    txn_id = txn.get('TransactionID', f'TXN_{transaction_idx}')
    amount = txn.get('TransactionAmt', 0)
    product = txn.get('ProductCD', 'unknown')
    email = txn.get('P_emaildomain', 'unknown')
    true_label = txn.get('isFraud', 0)
    
    # Print transaction info
    print_section("📦 TRANSACTION INPUT", Colors.BLUE)
    print(f"\n  Transaction ID: {Colors.BOLD}{txn_id}{Colors.END}")
    print(f"  Amount: {Colors.BOLD}${amount:,.2f}{Colors.END}")
    print(f"  Product: {product}")
    print(f"  Email Domain: {email}")
    print(f"  Card: {txn.get('card4', 'unknown')} ({txn.get('card6', 'unknown')})")
    print(f"  True Label: {'🚨 FRAUD' if true_label else '✅ LEGITIMATE'}")
    
    if show_details:
        input(f"\n{Colors.CYAN}Press Enter to run agents...{Colors.END}")
    
    # Run each agent with visual output
    print_section("🤖 AGENT ANALYSIS", Colors.CYAN)
    
    agent_results = {}
    
    # Agent 1: Sentinel
    print_agent_header("Sentinel Agent", "First-line anomaly detection", Colors.SENTINEL)
    agent_results['Sentinel'] = system.sentinel.analyze(txn)
    print_agent_result(agent_results['Sentinel'], Colors.SENTINEL)
    
    if show_details:
        time.sleep(0.5)
    
    # Agent 2: Network Analyzer
    print_agent_header("Network Analyzer", "Graph-based fraud ring detection", Colors.NETWORK)
    agent_results['NetworkAnalyzer'] = system.network.analyze(txn)
    print_agent_result(agent_results['NetworkAnalyzer'], Colors.NETWORK)
    
    if show_details:
        time.sleep(0.5)
    
    # Agent 3: Behavior Analyst
    print_agent_header("Behavior Analyst", "Temporal pattern analysis", Colors.BEHAVIOR)
    agent_results['BehaviorAnalyst'] = system.behavior.analyze(txn)
    print_agent_result(agent_results['BehaviorAnalyst'], Colors.BEHAVIOR)
    
    if show_details:
        time.sleep(0.5)
    
    # Agent 4: Compliance Officer
    print_agent_header("Compliance Officer", "DIID detection & regulatory compliance", Colors.COMPLIANCE)
    agent_results['ComplianceOfficer'] = system.compliance.analyze(txn)
    print_agent_result(agent_results['ComplianceOfficer'], Colors.COMPLIANCE)
    
    if show_details:
        input(f"\n{Colors.CYAN}Press Enter for auction coordination...{Colors.END}")
    
    # Auction Coordination
    print_section("🏛️ AUCTION COORDINATION", Colors.YELLOW)
    decision = system.coordinator.decide(agent_results, txn)
    print_auction_result(decision)
    
    if show_details:
        input(f"\n{Colors.CYAN}Press Enter for final decision...{Colors.END}")
    
    # Decisioner
    print_section("📋 DECISIONER ANALYSIS", Colors.DECISIONER)
    final_analysis = system.decisioner.analyze(decision)
    decision.update(final_analysis)
    
    print_final_decision(decision)
    
    print(">>> USING OPS-REALISTIC GRADING <<<")

    # ----------------------------
    # Correctness (ops-realistic)
    # ----------------------------
    action = decision.get('action', 'REVIEW').upper()
    true_is_fraud = 1 if true_label else 0

    if true_is_fraud == 1:
        # Fraud: DECLINE or REVIEW = acceptable (flagged)
        if action in ("DECLINE", "REVIEW"):
            is_correct = True
            verdict = f"{Colors.GREEN}✅ ACCEPTABLE (flagged fraud){Colors.END}"
        else:
            is_correct = False
            verdict = f"{Colors.RED}❌ MISS (false negative){Colors.END}"
    else:
        # Legit: APPROVE = correct; REVIEW = cautious; DECLINE = incorrect
        if action == "APPROVE":
            is_correct = True
            verdict = f"{Colors.GREEN}✅ CORRECT{Colors.END}"
        elif action == "REVIEW":
            is_correct = False
            verdict = f"{Colors.YELLOW}⚠️ CAUTIOUS (sent to review){Colors.END}"
        else:
            is_correct = False
            verdict = f"{Colors.RED}❌ INCORRECT (false decline){Colors.END}"

    print(f"\n{Colors.BOLD}Result: {Colors.END}{verdict}")
    return decision, is_correct



def main():
    """Main demo function"""
    print_banner()
    
    print(f"\n{Colors.YELLOW}Loading EcoFraud system...{Colors.END}")
    
    try:
        from LLM_NATIVE_KDD_READY_COMPLETE import CompleteLLMNativeEcoFraud, IEEECISDataset
    except ImportError as e:
        print(f"{Colors.RED}Error importing: {e}{Colors.END}")
        print("Make sure LLM_NATIVE_KDD_READY_COMPLETE.py is in your path")
        return
    
    # Initialize system
    print_section("⚙️ SYSTEM INITIALIZATION", Colors.CYAN)
    system = CompleteLLMNativeEcoFraud(model="llama3.2", enable_baseline=False)
    
    # Load dataset
    print_section("📊 LOADING DATASET", Colors.CYAN)
    dataset = IEEECISDataset()
    data = dataset.load(sample_size=500)
    
    # Find interesting demo transactions
    fraud_cases = data[data['isFraud'] == 1].head(3)
    legit_cases = data[data['isFraud'] == 0].head(3)
    
    print(f"\n  Found {len(fraud_cases)} fraud cases and {len(legit_cases)} legitimate cases for demo")
    
    # Demo menu
    while True:
        print(f"\n{Colors.CYAN}{'='*60}")
        print("  DEMO OPTIONS")
        print(f"{'='*60}{Colors.END}")
        print("  1. Demo a FRAUD transaction")
        print("  2. Demo a LEGITIMATE transaction")
        print("  3. Demo multiple transactions (quick mode)")
        print("  4. Custom transaction index")
        print("  5. Exit")
        
        choice = input(f"\n{Colors.CYAN}Select option (1-5): {Colors.END}").strip()
        
        if choice == '1':
            if len(fraud_cases) > 0:
                idx = fraud_cases.index[0]
                run_demo_transaction(system, dataset, idx, show_details=True)
            else:
                print("No fraud cases available")
                
        elif choice == '2':
            if len(legit_cases) > 0:
                idx = legit_cases.index[0]
                run_demo_transaction(system, dataset, idx, show_details=True)
            else:
                print("No legitimate cases available")
                
        elif choice == '3':
            print("\nRunning quick demo on 3 transactions...")
            correct = 0
            for i, idx in enumerate(list(fraud_cases.index[:2]) + list(legit_cases.index[:1])):
                print(f"\n{'='*80}")
                print(f"  Transaction {i+1}/3")
                print(f"{'='*80}")
                _, is_correct = run_demo_transaction(system, dataset, idx, show_details=False)
                if is_correct:
                    correct += 1
            print(f"\n{Colors.GREEN}Demo complete: {correct}/3 correct{Colors.END}")
            
        elif choice == '4':
            idx = int(input("Enter transaction index (0-499): "))
            run_demo_transaction(system, dataset, idx, show_details=True)
            
        elif choice == '5':
            print(f"\n{Colors.GREEN}Thank you for watching the demo!{Colors.END}")
            break
        else:
            print("Invalid choice")


if __name__ == "__main__":
    # Enable colors on Windows
    if os.name == 'nt':
        os.system('color')
    
    main()
