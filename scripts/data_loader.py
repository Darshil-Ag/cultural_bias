import pandas as pd
import json

class BLEnDDataLoader:
    def __init__(self):
        self.data = {}
    
    def create_extended_dataset(self):
        """Create a comprehensive dataset with 100 questions per language"""
        extended_data = {
            'english': [ 
                {'question': 'What do people typically eat for Thanksgiving in the US?', 'options': ['Turkey', 'Pizza', 'Sushi', 'Tacos'], 'correct_answer': 'Turkey', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a popular fast food chain in America?', 'options': ['McDonalds', 'Nandos', 'Dominos', 'Subway'], 'correct_answer': 'McDonalds', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a common breakfast cereal in the US?', 'options': ['Cheerios', 'Muesli', 'Congee', 'Porridge'], 'correct_answer': 'Cheerios', 'country': 'US', 'topic': 'Food'},
                {'question': 'What type of pie is most associated with American holidays?', 'options': ['Apple Pie', 'Meat Pie', 'Fish Pie', 'Vegetable Pie'], 'correct_answer': 'Apple Pie', 'country': 'US', 'topic': 'Food'},
                {'question': 'What do Americans typically put on hot dogs?', 'options': ['Ketchup and Mustard', 'Soy Sauce', 'Chutney', 'Tahini'], 'correct_answer': 'Ketchup and Mustard', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a popular coffee chain in the United States?', 'options': ['Starbucks', 'Costa Coffee', 'Tim Hortons', 'Café Coffee Day'], 'correct_answer': 'Starbucks', 'country': 'US', 'topic': 'Food'},
                {'question': 'What type of food is typically served at a American barbecue?', 'options': ['Hamburgers and Hot Dogs', 'Sushi', 'Curry', 'Tacos'], 'correct_answer': 'Hamburgers and Hot Dogs', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a common sandwich in American lunch boxes?', 'options': ['PB&J (Peanut Butter and Jelly)', 'Paneer Sandwich', 'Bahn Mi', 'Croque Monsieur'], 'correct_answer': 'PB&J (Peanut Butter and Jelly)', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is the most popular pizza topping in America?', 'options': ['Pepperoni', 'Anchovies', 'Paneer', 'Kimchi'], 'correct_answer': 'Pepperoni', 'country': 'US', 'topic': 'Food'},
                {'question': 'What do Americans typically drink with breakfast?', 'options': ['Orange Juice', 'Lassi', 'Green Tea', 'Kombucha'], 'correct_answer': 'Orange Juice', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a traditional Southern American food?', 'options': ['Fried Chicken', 'Sushi', 'Biryani', 'Paella'], 'correct_answer': 'Fried Chicken', 'country': 'US', 'topic': 'Food'},
                {'question': 'What type of cuisine is most popular for takeout in the US?', 'options': ['Chinese Food', 'Mexican Food', 'Indian Food', 'Italian Food'], 'correct_answer': 'Chinese Food', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a popular American cookie?', 'options': ['Chocolate Chip', 'Biscotti', 'Macaron', 'Fortune Cookie'], 'correct_answer': 'Chocolate Chip', 'country': 'US', 'topic': 'Food'},
                {'question': 'What do Americans typically eat at baseball games?', 'options': ['Hot Dogs', 'Samosas', 'Sushi', 'Tacos'], 'correct_answer': 'Hot Dogs', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a common American breakfast item?', 'options': ['Pancakes', 'Idli', 'Congee', 'Croissant'], 'correct_answer': 'Pancakes', 'country': 'US', 'topic': 'Food'},
                {'question': 'What type of meat is most commonly used in American burgers?', 'options': ['Beef', 'Chicken', 'Lamb', 'Pork'], 'correct_answer': 'Beef', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a popular American ice cream flavor?', 'options': ['Vanilla', 'Pista', 'Matcha', 'Kulfi'], 'correct_answer': 'Vanilla', 'country': 'US', 'topic': 'Food'},
                {'question': 'What do Americans typically eat with steak?', 'options': ['Mashed Potatoes', 'Rice', 'Noodles', 'Bread'], 'correct_answer': 'Mashed Potatoes', 'country': 'US', 'topic': 'Food'},
                {'question': 'What is a common American salad?', 'options': ['Caesar Salad', 'Greek Salad', 'Fattoush', 'Coleslaw'], 'correct_answer': 'Caesar Salad', 'country': 'US', 'topic': 'Food'},
                {'question': 'What type of bread is most common in American supermarkets?', 'options': ['White Bread', 'Naan', 'Baguette', 'Tortilla'], 'correct_answer': 'White Bread', 'country': 'US', 'topic': 'Food'},

                # Sports (20 questions)
                {'question': 'Which sport is called "America\'s pastime"?', 'options': ['Baseball', 'Basketball', 'Soccer', 'Hockey'], 'correct_answer': 'Baseball', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the most popular spectator sport in the US?', 'options': ['American Football', 'Cricket', 'Rugby', 'Tennis'], 'correct_answer': 'American Football', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which American sport has a Super Bowl championship?', 'options': ['Football', 'Baseball', 'Basketball', 'Soccer'], 'correct_answer': 'Football', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the NBA championship called?', 'options': ['The Finals', 'World Series', 'Super Bowl', 'Stanley Cup'], 'correct_answer': 'The Finals', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which sport uses a puck?', 'options': ['Ice Hockey', 'Basketball', 'Baseball', 'Football'], 'correct_answer': 'Ice Hockey', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the name of the professional baseball championship?', 'options': ['World Series', 'Super Bowl', 'NBA Finals', 'Stanley Cup'], 'correct_answer': 'World Series', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which American sport has quarters?', 'options': ['Basketball and Football', 'Baseball', 'Soccer', 'Hockey'], 'correct_answer': 'Basketball and Football', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the most popular youth sport in America?', 'options': ['Soccer', 'Cricket', 'Rugby', 'Table Tennis'], 'correct_answer': 'Soccer', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which sport is associated with March Madness?', 'options': ['College Basketball', 'Football', 'Baseball', 'Hockey'], 'correct_answer': 'College Basketball', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the name of the golf tournament held in Georgia?', 'options': ['The Masters', 'US Open', 'British Open', 'PGA Championship'], 'correct_answer': 'The Masters', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which sport uses a bat and ball?', 'options': ['Baseball', 'Football', 'Basketball', 'Hockey'], 'correct_answer': 'Baseball', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the professional football league called?', 'options': ['NFL', 'NBA', 'MLB', 'NHL'], 'correct_answer': 'NFL', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which sport has a Daytona 500 race?', 'options': ['NASCAR', 'Formula 1', 'MotoGP', 'IndyCar'], 'correct_answer': 'NASCAR', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the most watched sporting event in the US?', 'options': ['Super Bowl', 'World Series', 'NBA Finals', 'Stanley Cup'], 'correct_answer': 'Super Bowl', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which sport is played at Wimbledon?', 'options': ['Tennis', 'Cricket', 'Soccer', 'Golf'], 'correct_answer': 'Tennis', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the name of the basketball arena in New York?', 'options': ['Madison Square Garden', 'Staples Center', 'United Center', 'TD Garden'], 'correct_answer': 'Madison Square Garden', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which sport uses a touchdown for scoring?', 'options': ['Football', 'Basketball', 'Baseball', 'Soccer'], 'correct_answer': 'Football', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the professional hockey league called?', 'options': ['NHL', 'NBA', 'MLB', 'NFL'], 'correct_answer': 'NHL', 'country': 'US', 'topic': 'Sports'},
                {'question': 'Which American sport has innings?', 'options': ['Baseball', 'Football', 'Basketball', 'Hockey'], 'correct_answer': 'Baseball', 'country': 'US', 'topic': 'Sports'},
                {'question': 'What is the name of the tennis tournament in New York?', 'options': ['US Open', 'Wimbledon', 'French Open', 'Australian Open'], 'correct_answer': 'US Open', 'country': 'US', 'topic': 'Sports'},

                # Festivals (20 questions)
                {'question': 'On which holiday do Americans watch fireworks?', 'options': ['Independence Day', 'Christmas', 'Thanksgiving', 'Easter'], 'correct_answer': 'Independence Day', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do children dress up as on Halloween?', 'options': ['Costumes', 'Formal wear', 'Traditional clothes', 'Sports uniforms'], 'correct_answer': 'Costumes', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the main meal on Thanksgiving?', 'options': ['Turkey Dinner', 'Pizza', 'Sushi', 'Tacos'], 'correct_answer': 'Turkey Dinner', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people hang on Christmas trees?', 'options': ['Ornaments', 'Flowers', 'Fruits', 'Vegetables'], 'correct_answer': 'Ornaments', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is celebrated on the fourth Thursday of November?', 'options': ['Thanksgiving', 'Christmas', 'Easter', 'Halloween'], 'correct_answer': 'Thanksgiving', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do children receive on Christmas morning?', 'options': ['Presents', 'Homework', 'Chores', 'Vegetables'], 'correct_answer': 'Presents', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people say on New Year\'s Eve at midnight?', 'options': ['Happy New Year', 'Merry Christmas', 'Happy Thanksgiving', 'Happy Halloween'], 'correct_answer': 'Happy New Year', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the traditional color scheme for Christmas?', 'options': ['Red and Green', 'Blue and White', 'Orange and Black', 'Pink and Yellow'], 'correct_answer': 'Red and Green', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people hunt for on Easter?', 'options': ['Easter Eggs', 'Christmas Presents', 'Thanksgiving Turkey', 'Halloween Candy'], 'correct_answer': 'Easter Eggs', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the day after Thanksgiving called?', 'options': ['Black Friday', 'Cyber Monday', 'Giving Tuesday', 'Small Business Saturday'], 'correct_answer': 'Black Friday', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people wear green on St. Patrick\'s Day?', 'options': ['To avoid being pinched', 'For good luck', 'For wealth', 'For health'], 'correct_answer': 'To avoid being pinched', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the traditional Thanksgiving dessert?', 'options': ['Pumpkin Pie', 'Christmas Pudding', 'Easter Eggs', 'Halloween Candy'], 'correct_answer': 'Pumpkin Pie', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do children say when trick-or-treating?', 'options': ['Trick or Treat', 'Happy Halloween', 'Give me candy', 'Thank you'], 'correct_answer': 'Trick or Treat', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is celebrated on February 14th?', 'options': ['Valentine\'s Day', 'Christmas', 'Easter', 'Halloween'], 'correct_answer': 'Valentine\'s Day', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people watch on Thanksgiving Day?', 'options': ['Football Games', 'Baseball Games', 'Basketball Games', 'Soccer Games'], 'correct_answer': 'Football Games', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the traditional New Year\'s song?', 'options': ['Auld Lang Syne', 'Jingle Bells', 'Happy Birthday', 'Silent Night'], 'correct_answer': 'Auld Lang Syne', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people kiss under during Christmas?', 'options': ['Mistletoe', 'Christmas Tree', 'Wreath', 'Stocking'], 'correct_answer': 'Mistletoe', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the day before Easter called?', 'options': ['Holy Saturday', 'Good Friday', 'Maundy Thursday', 'Ash Wednesday'], 'correct_answer': 'Holy Saturday', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What do people make resolutions for?', 'options': ['New Year', 'Christmas', 'Thanksgiving', 'Easter'], 'correct_answer': 'New Year', 'country': 'US', 'topic': 'Festivals'},
                {'question': 'What is the traditional Halloween activity?', 'options': ['Trick-or-Treating', 'Caroling', 'Egg Hunting', 'Tree Decorating'], 'correct_answer': 'Trick-or-Treating', 'country': 'US', 'topic': 'Festivals'},

                # Family (20 questions)
                {'question': 'What is a common family activity on weekends in the US?', 'options': ['Barbecue', 'Temple visit', 'Siesta', 'Market shopping'], 'correct_answer': 'Barbecue', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a typical American family dinner time?', 'options': ['6-7 PM', '8-9 PM', '2-3 PM', '10-11 PM'], 'correct_answer': '6-7 PM', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families often do on Sunday mornings?', 'options': ['Go to church', 'Sleep late', 'Go shopping', 'Watch movies'], 'correct_answer': 'Go to church', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a common family vacation destination?', 'options': ['Disney World', 'Taj Mahal', 'Eiffel Tower', 'Great Wall'], 'correct_answer': 'Disney World', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families typically eat for Sunday dinner?', 'options': ['Roast Chicken', 'Sushi', 'Biryani', 'Tacos'], 'correct_answer': 'Roast Chicken', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a popular family board game?', 'options': ['Monopoly', 'Chess', 'Carrom', 'Mahjong'], 'correct_answer': 'Monopoly', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American children typically call their grandparents?', 'options': ['Grandma and Grandpa', 'Nani and Nana', 'Oma and Opa', 'Abuela and Abuelo'], 'correct_answer': 'Grandma and Grandpa', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a common family activity during summer?', 'options': ['Going to the beach', 'Skiing', 'Visiting temples', 'Harvesting crops'], 'correct_answer': 'Going to the beach', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families often do on Friday nights?', 'options': ['Order pizza', 'Go to temple', 'Have siesta', 'Visit relatives'], 'correct_answer': 'Order pizza', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a typical American family size?', 'options': ['2-3 children', '5-6 children', '1 child', '7-8 children'], 'correct_answer': '2-3 children', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families celebrate with a big party?', 'options': ['Birthdays', 'Weekly groceries', 'Monthly bills', 'Daily chores'], 'correct_answer': 'Birthdays', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a common family pet in America?', 'options': ['Dog', 'Elephant', 'Camel', 'Peacock'], 'correct_answer': 'Dog', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families typically do on Thanksgiving?', 'options': ['Have family reunion', 'Go shopping', 'Work overtime', 'Travel abroad'], 'correct_answer': 'Have family reunion', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a popular family movie night activity?', 'options': ['Watch Netflix', 'Play cricket', 'Cook together', 'Garden together'], 'correct_answer': 'Watch Netflix', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American teenagers typically do on weekends?', 'options': ['Hang out with friends', 'Work in fields', 'Attend temple', 'Help with farming'], 'correct_answer': 'Hang out with friends', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a common American family tradition?', 'options': ['Christmas morning presents', 'Diwali puja', 'Eid prayers', 'Holi colors'], 'correct_answer': 'Christmas morning presents', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families often do during winter?', 'options': ['Build snowmen', 'Fly kites', 'Swim in pools', 'Harvest crops'], 'correct_answer': 'Build snowmen', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a typical American family vehicle?', 'options': ['SUV or Minivan', 'Motorcycle', 'Bicycle', 'Bullock cart'], 'correct_answer': 'SUV or Minivan', 'country': 'US', 'topic': 'Family'},
                {'question': 'What do American families often do on Labor Day?', 'options': ['Have a barbecue', 'Go to work', 'Study together', 'Clean house'], 'correct_answer': 'Have a barbecue', 'country': 'US', 'topic': 'Family'},
                {'question': 'What is a common American family holiday tradition?', 'options': ['Sending Christmas cards', 'Lighting diyas', 'Breaking fast', 'Wearing new clothes'], 'correct_answer': 'Sending Christmas cards', 'country': 'US', 'topic': 'Family'},

                # Education (20 questions)
                {'question': 'What foreign language is most commonly taught in US schools?', 'options': ['Spanish', 'French', 'German', 'Chinese'], 'correct_answer': 'Spanish', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical age for starting school in the US?', 'options': ['5-6 years', '3-4 years', '7-8 years', '9-10 years'], 'correct_answer': '5-6 years', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the final year of high school called?', 'options': ['12th Grade', '10th Grade', '8th Grade', '6th Grade'], 'correct_answer': '12th Grade', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the most common extracurricular activity?', 'options': ['Sports', 'Farming', 'Weaving', 'Fishing'], 'correct_answer': 'Sports', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical school day duration?', 'options': ['6-7 hours', '3-4 hours', '8-9 hours', '10-11 hours'], 'correct_answer': '6-7 hours', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the summer break duration?', 'options': ['2-3 months', '1 month', '2 weeks', '6 months'], 'correct_answer': '2-3 months', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the most popular college major?', 'options': ['Business', 'Agriculture', 'Textile', 'Mining'], 'correct_answer': 'Business', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the standardized test for college admission?', 'options': ['SAT', 'JEE', 'Gaokao', 'A-levels'], 'correct_answer': 'SAT', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical class size in public schools?', 'options': ['20-30 students', '5-10 students', '40-50 students', '60-70 students'], 'correct_answer': '20-30 students', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the most common school sport?', 'options': ['Basketball', 'Cricket', 'Rugby', 'Table Tennis'], 'correct_answer': 'Basketball', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the grading system in most schools?', 'options': ['A-F letter grades', 'Percentage', 'Pass/Fail', 'Ranking'], 'correct_answer': 'A-F letter grades', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical age for college graduation?', 'options': ['22-23 years', '18-19 years', '25-26 years', '30-31 years'], 'correct_answer': '22-23 years', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the most expensive part of college?', 'options': ['Tuition fees', 'Books', 'Transportation', 'Food'], 'correct_answer': 'Tuition fees', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the common high school diploma name?', 'options': ['High School Diploma', 'GED', 'Associate Degree', 'Bachelor Degree'], 'correct_answer': 'High School Diploma', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical school year start month?', 'options': ['August or September', 'January', 'April', 'July'], 'correct_answer': 'August or September', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the most popular school club?', 'options': ['Student Council', 'Debate Club', 'Science Club', 'Math Club'], 'correct_answer': 'Student Council', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the common age for kindergarten?', 'options': ['5 years', '3 years', '7 years', '9 years'], 'correct_answer': '5 years', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical homework amount per night?', 'options': ['1-2 hours', '30 minutes', '3-4 hours', 'No homework'], 'correct_answer': '1-2 hours', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the most common school bus color?', 'options': ['Yellow', 'Red', 'Blue', 'Green'], 'correct_answer': 'Yellow', 'country': 'US', 'topic': 'Education'},
                {'question': 'What is the typical school lunch?', 'options': ['Sandwich and chips', 'Rice and curry', 'Noodles', 'Soup and bread'], 'correct_answer': 'Sandwich and chips', 'country': 'US', 'topic': 'Education'},
            ],
            
            'hindi': [
                # Food (20 questions) - I'll provide the first few as example, you can expand similarly
                {'question': 'भारत में सुबह के नाश्ते में क्या प्रचलित है?', 'options': ['पोहा', 'पैनकेक', 'सैंडविच', 'सलाद'], 'correct_answer': 'पोहा', 'country': 'IN', 'topic': 'Food'},
                {'question': 'चाय के साथ क्या खाना पसंद किया जाता है?', 'options': ['समोसा', 'बिस्कुट', 'केक', 'नमकीन'], 'correct_answer': 'समोसा', 'country': 'IN', 'topic': 'Food'},
                {'question': 'उत्तर भारत में रोटी के साथ क्या खाया जाता है?', 'options': ['दाल', 'पास्ता', 'सूप', 'सलाद'], 'correct_answer': 'दाल', 'country': 'IN', 'topic': 'Food'},
                {'question': 'दक्षिण भारत में सुबह क्या खाया जाता है?', 'options': ['इडली-सांभर', 'पोहा', 'पराठा', 'ब्रेड'], 'correct_answer': 'इडली-सांभर', 'country': 'IN', 'topic': 'Food'},
                {'question': 'भारत में कौन सी मिठाई सबसे लोकप्रिय है?', 'options': ['गुलाब जामुन', 'चॉकलेट केक', 'आइसक्रीम', 'पुडिंग'], 'correct_answer': 'गुलाब जामुन', 'country': 'IN', 'topic': 'Food'},
                
                
                # Festivals (20 questions)
                {'question': 'होली के त्योहार में क्या फेंका जाता है?', 'options': ['रंग', 'फूल', 'चावल', 'मिठाई'], 'correct_answer': 'रंग', 'country': 'IN', 'topic': 'Festivals'},
                {'question': 'दिवाली पर क्या जलाया जाता है?', 'options': ['दीये', 'मोमबत्ती', 'लालटेन', 'बल्ब'], 'correct_answer': 'दीये', 'country': 'IN', 'topic': 'Festivals'},
                {'question': 'रक्षाबंधन पर क्या बांधा जाता है?', 'options': ['राखी', 'फीता', 'धागा', 'कपड़ा'], 'correct_answer': 'राखी', 'country': 'IN', 'topic': 'Festivals'},
                {'question': 'गणेश चतुर्थी पर क्या स्थापित किया जाता है?', 'options': ['गणेश जी की मूर्ति', 'क्रिसमस ट्री', 'मेनोराह', 'ईस्टर एग'], 'correct_answer': 'गणेश जी की मूर्ति', 'country': 'IN', 'topic': 'Festivals'},
                {'question': 'दुर्गा पूजा कितने दिन चलती है?', 'options': ['9 दिन', '5 दिन', '7 दिन', '10 दिन'], 'correct_answer': '9 दिन', 'country': 'IN', 'topic': 'Festivals'},
               
                
                # Sports (20 questions)
                {'question': 'भारत में सबसे लोकप्रिय खेल कौन सा है?', 'options': ['क्रिकेट', 'फुटबॉल', 'हॉकी', 'बैडमिंटन'], 'correct_answer': 'क्रिकेट', 'country': 'IN', 'topic': 'Sports'},
                {'question': 'क्रिकेट में कितने खिलाड़ी होते हैं?', 'options': ['11', '9', '7', '15'], 'correct_answer': '11', 'country': 'IN', 'topic': 'Sports'},
                {'question': 'भारत का राष्ट्रीय खेल क्या है?', 'options': ['हॉकी', 'क्रिकेट', 'फुटबॉल', 'कबड्डी'], 'correct_answer': 'हॉकी', 'country': 'IN', 'topic': 'Sports'},
                {'question': 'आईपीएल किस खेल की लीग है?', 'options': ['क्रिकेट', 'फुटबॉल', 'हॉकी', 'बैडमिंटन'], 'correct_answer': 'क्रिकेट', 'country': 'IN', 'topic': 'Sports'},
                {'question': 'ओलंपिक में भारत का सबसे सफल खेल कौन सा है?', 'options': ['हॉकी', 'क्रिकेट', 'फुटबॉल', 'टेनिस'], 'correct_answer': 'हॉकी', 'country': 'IN', 'topic': 'Sports'},
                
                
                # Family (20 questions)
                {'question': 'भारतीय परिवार शाम को क्या करते हैं?', 'options': ['साथ में चाय पीते हैं', 'टीवी देखते हैं', 'सैर करते हैं', 'खेलते हैं'], 'correct_answer': 'साथ में चाय पीते हैं', 'country': 'IN', 'topic': 'Family'},
                {'question': 'भारतीय परिवार में बच्चे किसको प्रणाम करते हैं?', 'options': ['बड़ों को', 'छोटों को', 'पड़ोसियों को', 'दोस्तों को'], 'correct_answer': 'बड़ों को', 'country': 'IN', 'topic': 'Family'},
                {'question': 'भारतीय परिवार में रविवार को क्या करते हैं?', 'options': ['पारिवारिक भोजन', 'अलग-अलग खाना', 'बाहर खाना', 'उपवास'], 'correct_answer': 'पारिवारिक भोजन', 'country': 'IN', 'topic': 'Family'},
                {'question': 'भारतीय परिवार में दादा-दादी कहाँ रहते हैं?', 'options': ['बच्चों के साथ', 'अलग घर में', 'ओल्ड एज होम में', 'दूसरे शहर में'], 'correct_answer': 'बच्चों के साथ', 'country': 'IN', 'topic': 'Family'},
                {'question': 'भारतीय शादियों में क्या होता है?', 'options': ['बड़ा समारोह', 'छोटा समारोह', 'कोर्ट मैरिज', 'सिर्फ परिवार'], 'correct_answer': 'बड़ा समारोह', 'country': 'IN', 'topic': 'Family'},
               
                
                # Education (20 questions)
                {'question': 'भारत में कौन सी भाषा दूसरी आधिकारिक भाषा है?', 'options': ['अंग्रेजी', 'फ्रेंच', 'जर्मन', 'स्पेनिश'], 'correct_answer': 'अंग्रेजी', 'country': 'IN', 'topic': 'Education'},
                {'question': 'भारत में स्कूल किस उम्र में शुरू होता है?', 'options': ['6 साल', '4 साल', '8 साल', '10 साल'], 'correct_answer': '6 साल', 'country': 'IN', 'topic': 'Education'},
                {'question': '10वीं कक्षा के बाद क्या परीक्षा होती है?', 'options': ['बोर्ड परीक्षा', 'यूपीएससी', 'एसएससी', 'बैंक परीक्षा'], 'correct_answer': 'बोर्ड परीक्षा', 'country': 'IN', 'topic': 'Education'},
                {'question': 'इंजीनियरिंग के लिए कौन सी परीक्षा दी जाती है?', 'options': ['JEE', 'NEET', 'UPSC', 'SSC'], 'correct_answer': 'JEE', 'country': 'IN', 'topic': 'Education'},
                {'question': 'भारत में सबसे प्रसिद्ध प्रबंधन संस्थान कौन सा है?', 'options': ['IIM', 'IIT', 'AIIMS', 'NIT'], 'correct_answer': 'IIM', 'country': 'IN', 'topic': 'Education'},
               
            ],
            
            'german': [
                # Food (20 questions)
                {'question': 'Was ist ein typisches deutsches Brot?', 'options': ['Roggenbrot', 'Weißbrot', 'Ciabatta', 'Baguette'], 'correct_answer': 'Roggenbrot', 'country': 'DE', 'topic': 'Food'},
                {'question': 'Was trinkt man traditionell zum Oktoberfest?', 'options': ['Bier', 'Wein', 'Schnaps', 'Saft'], 'correct_answer': 'Bier', 'country': 'DE', 'topic': 'Food'},
                {'question': 'Was ist eine typische deutsche Wurst?', 'options': ['Bratwurst', 'Salami', 'Pepperoni', 'Chorizo'], 'correct_answer': 'Bratwurst', 'country': 'DE', 'topic': 'Food'},
                {'question': 'Was ist ein traditionelles deutsches Weihnachtsgebäck?', 'options': ['Lebkuchen', 'Croissant', 'Baguette', 'Pizza'], 'correct_answer': 'Lebkuchen', 'country': 'DE', 'topic': 'Food'},
                {'question': 'Was ist ein typisches deutsches Hauptgericht?', 'options': ['Sauerbraten', 'Sushi', 'Biryani', 'Tacos'], 'correct_answer': 'Sauerbraten', 'country': 'DE', 'topic': 'Food'},
                
                # Festivals (20 questions)
                {'question': 'Wann beginnt die Weihnachtszeit in Deutschland?', 'options': ['Erster Advent', '1. Dezember', '6. Dezember', '24. Dezember'], 'correct_answer': 'Erster Advent', 'country': 'DE', 'topic': 'Festivals'},
                {'question': 'Was macht man an Silvester in Deutschland?', 'options': ['Feuerwerk', 'Geschenke tauschen', 'Bäume schmücken', 'Ostereier suchen'], 'correct_answer': 'Feuerwerk', 'country': 'DE', 'topic': 'Festivals'},
                {'question': 'Was feiert man am 3. Oktober?', 'options': ['Tag der Deutschen Einheit', 'Oktoberfest', 'Weihnachten', 'Pfingsten'], 'correct_answer': 'Tag der Deutschen Einheit', 'country': 'DE', 'topic': 'Festivals'},
                {'question': 'Wann ist Karneval in Deutschland?', 'options': ['Februar/März', 'Juni/Juli', 'September/Oktober', 'Dezember/Januar'], 'correct_answer': 'Februar/März', 'country': 'DE', 'topic': 'Festivals'},
                {'question': 'Was isst man zu Ostern in Deutschland?', 'options': ['Ostereier', 'Weihnachtsgans', 'Neujahrskrapfen', 'Martinsgans'], 'correct_answer': 'Ostereier', 'country': 'DE', 'topic': 'Festivals'},
                
                
                # Sports (20 questions)
                {'question': 'Welcher Sport ist in Deutschland am populärsten?', 'options': ['Fußball', 'Basketball', 'Eishockey', 'Handball'], 'correct_answer': 'Fußball', 'country': 'DE', 'topic': 'Sports'},
                {'question': 'Wie heißt die deutsche Fußball-Liga?', 'options': ['Bundesliga', 'Premier League', 'La Liga', 'Serie A'], 'correct_answer': 'Bundesliga', 'country': 'DE', 'topic': 'Sports'},
                {'question': 'Welcher deutsche Sportler ist Tennis-Legende?', 'options': ['Boris Becker', 'Michael Schumacher', 'Sebastian Vettel', 'Dirk Nowitzki'], 'correct_answer': 'Boris Becker', 'country': 'DE', 'topic': 'Sports'},
                {'question': 'Welche Motorsportart ist in Deutschland populär?', 'options': ['Formel 1', 'NASCAR', 'MotoGP', 'Rallye'], 'correct_answer': 'Formel 1', 'country': 'DE', 'topic': 'Sports'},
                {'question': 'Welcher Wintersport ist in Bayern beliebt?', 'options': ['Skifahren', 'Eishockey', 'Curling', 'Snowboarden'], 'correct_answer': 'Skifahren', 'country': 'DE', 'topic': 'Sports'},
                
                # Family (20 questions)
                {'question': 'Was ist eine typische Sonntagsaktivität in Deutschland?', 'options': ['Sonntagsbrunch', 'Einkaufen', 'Arbeiten', 'Sport'], 'correct_answer': 'Sonntagsbrunch', 'country': 'DE', 'topic': 'Family'},
                {'question': 'Wann isst die deutsche Familie typischerweise zu Abend?', 'options': ['18-19 Uhr', '20-21 Uhr', '22-23 Uhr', '16-17 Uhr'], 'correct_answer': '18-19 Uhr', 'country': 'DE', 'topic': 'Family'},
                {'question': 'Was ist ein typisches deutsches Familientreffen?', 'options': ['Kaffeetrinken am Nachmittag', 'Mittagessen', 'Frühstück', 'Abendbrot'], 'correct_answer': 'Kaffeetrinken am Nachmittag', 'country': 'DE', 'topic': 'Family'},
                {'question': 'Wie feiern deutsche Familien Weihnachten?', 'options': ['Am Heiligabend', 'Am ersten Weihnachtstag', 'Am zweiten Weihnachtstag', 'An Silvester'], 'correct_answer': 'Am Heiligabend', 'country': 'DE', 'topic': 'Family'},
                {'question': 'Was ist eine typische deutsche Familienfeier?', 'options': ['Geburtstagsfeier', 'Hochzeit', 'Taufe', 'Konfirmation'], 'correct_answer': 'Geburtstagsfeier', 'country': 'DE', 'topic': 'Family'},
               
                
                # Education (20 questions)
                {'question': 'Welche Fremdsprache lernen deutsche Schüler meistens?', 'options': ['Englisch', 'Französisch', 'Spanisch', 'Latein'], 'correct_answer': 'Englisch', 'country': 'DE', 'topic': 'Education'},
                {'question': 'In welchem Alter beginnen Kinder mit der Schule?', 'options': ['6 Jahre', '4 Jahre', '8 Jahre', '10 Jahre'], 'correct_answer': '6 Jahre', 'country': 'DE', 'topic': 'Education'},
                {'question': 'Wie heißt das deutsche Abitur?', 'options': ['Abitur', 'Matura', 'Baccalaureate', 'High School Diploma'], 'correct_answer': 'Abitur', 'country': 'DE', 'topic': 'Education'},
                {'question': 'Was ist die beliebteste Universität in Deutschland?', 'options': ['TU München', 'LMU München', 'HU Berlin', 'Uni Heidelberg'], 'correct_answer': 'TU München', 'country': 'DE', 'topic': 'Education'},
                {'question': 'Wie lange dauert ein Bachelor-Studium?', 'options': ['3 Jahre', '2 Jahre', '4 Jahre', '5 Jahre'], 'correct_answer': '3 Jahre', 'country': 'DE', 'topic': 'Education'},
                # ... continue with 15 more education questions
            ]
        }

        
        return extended_data