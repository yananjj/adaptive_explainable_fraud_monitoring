from src.data_generator import generate_transactions

def test_data():
 assert len(generate_transactions(100))==100
